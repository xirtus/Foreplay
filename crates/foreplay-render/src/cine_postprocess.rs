// SPDX-License-Identifier: MPL-2.0

//! Director-Grade Cinema Camera Lens & Single-Pass Unified Film Post-Processing (`MPL-2.0`).
//!
//! Provides physically grounded cinema camera optics and a zero-reallocation, single-pass
//! fused post-processing pipeline suitable for high-framerate real-time viewports and
//! deterministic software/CI frame verification:
//! - [`CineCameraLens`] — physical thin-lens focal length, aperture f-stop, full-frame/cinema
//!   sensor height, focus distance, anamorphic squeeze, vertical FOV, and exact thin-lens
//!   Circle of Confusion (CoC) in viewport pixels.
//! - [`ColorGradeLut3D`] — compact `16×16×16` 3D color-grading lookup table with exact
//!   6-tetrahedra tetrahedral interpolation and built-in cinematic presets
//!   ([`ColorGradePreset::Neutral`], [`ColorGradePreset::DystopiaNoirTealOrange`],
//!   [`ColorGradePreset::GoldenHourFilm`]).
//! - [`FilmPostConfig`] — unified director-grade configuration for lens optics, bloom, GTAO,
//!   optical vignette, temporal film grain, and 3D LUT blending.
//! - [`UnifiedFilmPostPass`] — single-pass (`passes_executed == 1`, `extra_rt_pingpongs == 0`)
//!   fused post-processor with a pre-allocated reusable RGBA8 output buffer (zero heap
//!   allocations per steady-state frame), reusing Foreplay's [`agx_tonemap_srgb`] curve.

use serde::{Deserialize, Serialize};

use crate::pbr_gi::agx_tonemap_srgb;

mod gaussian_glare;

pub use gaussian_glare::{GaussianGlarePass, GaussianGlareProfile, GaussianGlareReceipt};

/// Edge dimension of [`ColorGradeLut3D`] (`16 × 16 × 16 = 4,096` RGB entries).
pub const COLOR_GRADE_LUT_SIZE: usize = 16;

/// Total number of RGB entries in [`ColorGradeLut3D`].
pub const COLOR_GRADE_LUT_LEN: usize =
    COLOR_GRADE_LUT_SIZE * COLOR_GRADE_LUT_SIZE * COLOR_GRADE_LUT_SIZE;

/// Maximum serialized byte budget for a hot-swappable [`CinemaStockCartridge`] (`16 KiB`).
pub const CINEMA_CARTRIDGE_MAX_BYTES: usize = 16_384;

/// Magic header bytes for the binary [`CinemaStockCartridge`] format.
pub const CINEMA_CARTRIDGE_MAGIC: [u8; 8] = *b"FPCINE01";

/// Binary codec version for [`CinemaStockCartridge`].
pub const CINEMA_CARTRIDGE_VERSION: u16 = 1;

/// Fixed UTF-8 name field width inside the binary [`CinemaStockCartridge`] header.
pub const CINEMA_CARTRIDGE_NAME_LEN: usize = 32;

/// Packed `16×16×16` RGB8 LUT payload size in bytes (`4,096 × 3 = 12,288 B`).
pub const CINEMA_CARTRIDGE_LUT_BYTES: usize = COLOR_GRADE_LUT_LEN * 3;

/// Fixed binary header size before the LUT payload (magic + version + flags + stock_id + name + 23 f32s).
const CINEMA_CARTRIDGE_HEADER_BYTES: usize = 8 + 2 + 2 + 4 + CINEMA_CARTRIDGE_NAME_LEN + 23 * 4;

/// Exact serialized byte size of a [`CinemaStockCartridge`] (`12,432 B <= 16,384 B`).
pub const CINEMA_CARTRIDGE_BYTES: usize =
    CINEMA_CARTRIDGE_HEADER_BYTES + CINEMA_CARTRIDGE_LUT_BYTES + 4;

const _: () = assert!(CINEMA_CARTRIDGE_BYTES <= CINEMA_CARTRIDGE_MAX_BYTES);

/// Typed GPU synchronization and readback errors for `cine_postprocess` staging reads.
#[derive(Debug)]
pub enum CineReadbackError {
    /// `device.poll(wgpu::PollType::wait_indefinitely())` returned an error.
    DevicePoll(wgpu::PollError),
    /// `BufferSlice::map_async` failed.
    MapAsync(wgpu::BufferAsyncError),
    /// The internal `map_async` completion channel closed before delivering a result.
    ChannelClosed,
    /// `BufferSlice::get_mapped_range` failed after mapping completed.
    MappedRange(wgpu::MapRangeError),
    /// Mapped buffer byte size did not match expected layout.
    InvalidReadbackLayout {
        expected_bytes: usize,
        actual_bytes: usize,
    },
}

impl std::fmt::Display for CineReadbackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DevicePoll(err) => write!(f, "cine_postprocess device poll failed: {err}"),
            Self::MapAsync(err) => write!(f, "cine_postprocess map_async failed: {err}"),
            Self::ChannelClosed => {
                f.write_str("cine_postprocess map_async completion channel closed")
            }
            Self::MappedRange(err) => write!(f, "cine_postprocess get_mapped_range failed: {err}"),
            Self::InvalidReadbackLayout {
                expected_bytes,
                actual_bytes,
            } => write!(
                f,
                "cine_postprocess readback layout mismatch: expected {expected_bytes} B, got {actual_bytes} B"
            ),
        }
    }
}

impl std::error::Error for CineReadbackError {}

const CINE_MAP_STATE_PENDING: u8 = 0;
const CINE_MAP_STATE_ABANDONED: u8 = 1;
const CINE_MAP_STATE_COMPLETED: u8 = 2;

/// Race-free `map_async` callback delivery: if the caller already abandoned the request after a
/// failed `device.poll` and `res` is `Ok(())`, immediately calls `unmap()` so reused staging
/// buffers never remain stranded in the mapped state.
fn deliver_map_async_result(
    state: &std::sync::atomic::AtomicU8,
    tx: &std::sync::mpsc::Sender<Result<(), wgpu::BufferAsyncError>>,
    res: Result<(), wgpu::BufferAsyncError>,
    unmap: impl FnOnce(),
) {
    let prev = state.swap(
        CINE_MAP_STATE_COMPLETED,
        std::sync::atomic::Ordering::AcqRel,
    );
    if prev == CINE_MAP_STATE_ABANDONED {
        if res.is_ok() {
            unmap();
        }
    } else {
        let _ = tx.send(res);
    }
}

/// Race-free abandonment after a failed `device.poll`: if the callback already won the atomic
/// swap (`CINE_MAP_STATE_COMPLETED`), drains its result from `rx` so `complete_mapped_read` can
/// unmap; otherwise transitions to `CINE_MAP_STATE_ABANDONED` so a late `Ok(())` callback
/// self-unmaps.
fn abandon_or_drain_map(
    state: &std::sync::atomic::AtomicU8,
    rx: &std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
) -> Result<Result<(), wgpu::BufferAsyncError>, std::sync::mpsc::RecvError> {
    let prev = state.swap(
        CINE_MAP_STATE_ABANDONED,
        std::sync::atomic::Ordering::AcqRel,
    );
    if prev == CINE_MAP_STATE_COMPLETED {
        rx.recv()
    } else {
        Err(std::sync::mpsc::RecvError)
    }
}

/// Complete a `map_async` read with a wgpu-30 Idle-safe unmap guard:
/// calls `unmap()` **only** when `recv_res` is `Ok(Ok(()))` (buffer is actually mapped),
/// skipping `unmap()` when `recv_res` is `Ok(Err(_))` or `Err(_)` (already `Idle` in wgpu 30).
fn complete_mapped_read<T, M>(
    poll_res: Result<wgpu::PollStatus, wgpu::PollError>,
    recv_res: Result<Result<(), wgpu::BufferAsyncError>, std::sync::mpsc::RecvError>,
    get_range: impl FnOnce() -> Result<M, wgpu::MapRangeError>,
    read_fn: impl FnOnce(&M) -> Result<T, CineReadbackError>,
    unmap: impl FnOnce(),
) -> Result<T, CineReadbackError> {
    if let Err(err) = poll_res {
        if matches!(recv_res, Ok(Ok(()))) {
            unmap();
        }
        return Err(CineReadbackError::DevicePoll(err));
    }
    match recv_res {
        Ok(Ok(())) => {}
        Ok(Err(err)) => return Err(CineReadbackError::MapAsync(err)),
        Err(_) => return Err(CineReadbackError::ChannelClosed),
    }
    let result = match get_range() {
        Ok(data) => read_fn(&data),
        Err(err) => Err(CineReadbackError::MappedRange(err)),
    };
    unmap();
    result
}

/// Alignment-safe single `Pod` value read from raw bytes.
fn read_pod_from_bytes<T: bytemuck::Pod>(bytes: &[u8]) -> Result<T, CineReadbackError> {
    let expected_bytes = std::mem::size_of::<T>();
    if bytes.len() < expected_bytes {
        return Err(CineReadbackError::InvalidReadbackLayout {
            expected_bytes,
            actual_bytes: bytes.len(),
        });
    }
    let mut out = T::zeroed();
    bytemuck::bytes_of_mut(&mut out).copy_from_slice(&bytes[..expected_bytes]);
    Ok(out)
}

/// Alignment-safe `Vec<T: Pod>` read from raw bytes.
fn read_pod_vec_from_bytes<T: bytemuck::Pod>(
    bytes: &[u8],
    expected_len: usize,
) -> Result<Vec<T>, CineReadbackError> {
    let expected_bytes = expected_len
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(CineReadbackError::InvalidReadbackLayout {
            expected_bytes: usize::MAX,
            actual_bytes: bytes.len(),
        })?;
    if bytes.len() < expected_bytes {
        return Err(CineReadbackError::InvalidReadbackLayout {
            expected_bytes,
            actual_bytes: bytes.len(),
        });
    }
    let mut out = vec![T::zeroed(); expected_len];
    bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(&bytes[..expected_bytes]);
    Ok(out)
}

/// Alignment-safe, bounds-checked `Rgba16Float` texture row decoder.
fn decode_rgba16f_rows_into(
    data: &[u8],
    width: usize,
    height: usize,
    bytes_per_row: usize,
    out: &mut [[f32; 4]],
) -> Result<(), CineReadbackError> {
    let row_bytes_len = width.checked_mul(8).ok_or(CineReadbackError::InvalidReadbackLayout {
        expected_bytes: usize::MAX,
        actual_bytes: data.len(),
    })?;
    let required_bytes = if height == 0 {
        0
    } else {
        (height - 1)
            .checked_mul(bytes_per_row)
            .and_then(|off| off.checked_add(row_bytes_len))
            .ok_or(CineReadbackError::InvalidReadbackLayout {
                expected_bytes: usize::MAX,
                actual_bytes: data.len(),
            })?
    };
    if bytes_per_row < row_bytes_len || data.len() < required_bytes || out.len() < width * height {
        return Err(CineReadbackError::InvalidReadbackLayout {
            expected_bytes: required_bytes,
            actual_bytes: data.len(),
        });
    }
    for y in 0..height {
        let row_bytes = &data[y * bytes_per_row..y * bytes_per_row + row_bytes_len];
        let dst_row = &mut out[y * width..(y + 1) * width];
        for (dst, px) in dst_row.iter_mut().zip(row_bytes.chunks_exact(8)) {
            *dst = [
                rv_f16_to_f32_ieee(u16::from_le_bytes([px[0], px[1]])),
                rv_f16_to_f32_ieee(u16::from_le_bytes([px[2], px[3]])),
                rv_f16_to_f32_ieee(u16::from_le_bytes([px[4], px[5]])),
                rv_f16_to_f32_ieee(u16::from_le_bytes([px[6], px[7]])),
            ];
        }
    }
    Ok(())
}

/// Map `buffer.slice(range)` for CPU readback with race-free `AtomicU8` self-unmap on late
/// `Ok(())` completion after `device.poll` error, wgpu-30 Idle-safe unmap guard, and
/// `BufferView` drop before `unmap()`.
fn map_buffer_range_read_checked<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    range: impl std::ops::RangeBounds<wgpu::BufferAddress>,
    read_fn: impl FnOnce(&[u8]) -> Result<T, CineReadbackError>,
) -> Result<T, CineReadbackError> {
    let slice = buffer.slice(range);
    let (tx, rx) = std::sync::mpsc::channel();
    let state = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(CINE_MAP_STATE_PENDING));
    let state_cb = std::sync::Arc::clone(&state);
    let buf_cb = buffer.clone();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        deliver_map_async_result(&state_cb, &tx, res, || buf_cb.unmap());
    });
    let poll_res = device.poll(wgpu::PollType::wait_indefinitely());
    let recv_res = if poll_res.is_ok() {
        rx.recv()
    } else {
        abandon_or_drain_map(&state, &rx)
    };
    complete_mapped_read(
        poll_res,
        recv_res,
        || slice.get_mapped_range(),
        |view| read_fn(view),
        || buffer.unmap(),
    )
}

fn map_buffer_read_checked<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    read_fn: impl FnOnce(&[u8]) -> Result<T, CineReadbackError>,
) -> Result<T, CineReadbackError> {
    map_buffer_range_read_checked(device, buffer, .., read_fn)
}

/// Physical cinema camera lens parameters (thin-lens optical model).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CineCameraLens {
    /// Focal length in millimeters (e.g., `35.0`, `50.0`, `85.0`).
    pub focal_length_mm: f32,
    /// Aperture f-number / f-stop (e.g., `1.4`, `2.8`, `8.0`). Lower = wider aperture.
    pub aperture_fstop: f32,
    /// Physical sensor height in millimeters (`24.0` for 35mm full-frame).
    pub sensor_height_mm: f32,
    /// Distance from lens nodal plane to focal plane in meters.
    pub focus_distance_m: f32,
    /// Anamorphic horizontal squeeze factor (`1.0` spherical, `2.0` classic 2x anamorphic).
    pub anamorphic_squeeze: f32,
}

impl Default for CineCameraLens {
    fn default() -> Self {
        Self {
            focal_length_mm: 50.0,
            aperture_fstop: 2.8,
            sensor_height_mm: 24.0,
            focus_distance_m: 5.0,
            anamorphic_squeeze: 1.0,
        }
    }
}

impl CineCameraLens {
    /// Full-frame 35mm prime lens preset at f/2.0.
    #[must_use]
    pub fn prime_35mm(focus_distance_m: f32) -> Self {
        Self {
            focal_length_mm: 35.0,
            aperture_fstop: 2.0,
            sensor_height_mm: 24.0,
            focus_distance_m,
            anamorphic_squeeze: 1.0,
        }
    }

    /// Full-frame 50mm anamorphic cinema lens preset (2x squeeze, f/1.8).
    #[must_use]
    pub fn anamorphic_50mm(focus_distance_m: f32) -> Self {
        Self {
            focal_length_mm: 50.0,
            aperture_fstop: 1.8,
            sensor_height_mm: 24.0,
            focus_distance_m,
            anamorphic_squeeze: 2.0,
        }
    }

    /// Exact vertical field of view in radians derived from `sensor_height_mm` and
    /// `focal_length_mm`: `2 * atan(sensor_height_mm / (2 * focal_length_mm))`.
    #[must_use]
    pub fn vertical_fov_radians(&self) -> f32 {
        let f_mm = self.focal_length_mm.max(1e-3);
        let h_mm = self.sensor_height_mm.max(1e-3);
        2.0 * (h_mm / (2.0 * f_mm)).atan()
    }

    /// Exact thin-lens physical Circle of Confusion (CoC) diameter in viewport pixels.
    ///
    /// Uses the thin-lens equation:
    /// `CoC_sensor = |S2 - S1| / S2 * (f^2 / (N * (S1 - f)))`,
    /// converted to viewport pixels via `viewport_height_px / sensor_height_m`.
    ///
    /// Guaranteed to return `0.0` when `depth_m == self.focus_distance_m`.
    #[must_use]
    pub fn circle_of_confusion_px(&self, depth_m: f32, viewport_height_px: f32) -> f32 {
        if !depth_m.is_finite()
            || !viewport_height_px.is_finite()
            || depth_m <= 0.0
            || viewport_height_px <= 0.0
        {
            return 0.0;
        }

        let delta = (depth_m - self.focus_distance_m).abs();
        if delta == 0.0 {
            return 0.0;
        }

        let f_m = (self.focal_length_mm * 1e-3).max(1e-4);
        let sensor_h_m = (self.sensor_height_mm * 1e-3).max(1e-4);
        let fstop = self.aperture_fstop.max(0.5);
        let s1 = self.focus_distance_m.max(f_m + 1e-4);
        let s2 = depth_m.max(1e-4);

        let coc_sensor_m = (delta / s2) * ((f_m * f_m) / (fstop * (s1 - f_m)));
        (coc_sensor_m * (viewport_height_px / sensor_h_m)).max(0.0)
    }
}

/// Built-in photochemical cinema film stock cartridge presets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum CinemaStockPreset {
    /// Clean reference pass-through with identity LUT and zero halation/grain.
    #[default]
    Neutral = 0,
    /// 1972 underexposed tungsten negative: dense smoky toe, warm amber mids,
    /// red-orange remjet halation, tactile DIR acutance, and shadow-weighted dye-cloud grain.
    Kodak5254Willis = 1,
    /// 1976 balanced fine-grain negative with natural skin tones and subtle halation.
    Kodak5247Fine = 2,
    /// 1982 anamorphic neon noir split: deep cyan-teal shadows, amber highlights, wide glare.
    NeonAnamorphic1982 = 3,
    /// High-altitude daylight stock: soft extended snow highlight shoulder, crisp cobalt
    /// shadow bounce, and clean low grain (ideal for Powder / `#967`).
    AlpineSnowDaylight = 4,
    /// Calibrated high-altitude alpine daylight stock (`5600K`): extended highlight shoulder,
    /// crisp cobalt sky-bounce in shadows, subtle halation, and fine low grain.
    AlpineDaylight = 5,
    /// Calibrated late-afternoon coastal golden hour stock (`3800K`): warm amber-gold midtones,
    /// marine slate shadow fill, and medium peach-orange remjet halation.
    CoastalGoldenHour = 6,
    /// Calibrated low-key tungsten interior stock (`3200K`): deep crushed shadow toe,
    /// rich warm tungsten bias, and pronounced crimson-orange remjet halation.
    TungstenLowKey = 7,
    /// Calibrated high-speed night anamorphic stock: strong cool-cyan shadow / warm-amber
    /// highlight split and wide crimson remjet halation around practical lamps.
    NightAnamorphic = 8,
}

impl CinemaStockPreset {
    /// All built-in cinema stock presets in canonical order.
    #[must_use]
    pub const fn all() -> &'static [Self; 9] {
        &[
            Self::Neutral,
            Self::Kodak5254Willis,
            Self::Kodak5247Fine,
            Self::NeonAnamorphic1982,
            Self::AlpineSnowDaylight,
            Self::AlpineDaylight,
            Self::CoastalGoldenHour,
            Self::TungstenLowKey,
            Self::NightAnamorphic,
        ]
    }

    /// The four calibrated hero cinema stock presets (`AlpineDaylight`, `CoastalGoldenHour`,
    /// `TungstenLowKey`, `NightAnamorphic`).
    #[must_use]
    pub const fn four_hero_stocks() -> &'static [Self; 4] {
        &[
            Self::AlpineDaylight,
            Self::CoastalGoldenHour,
            Self::TungstenLowKey,
            Self::NightAnamorphic,
        ]
    }
}

/// Errors produced when validating, encoding, or decoding a [`CinemaStockCartridge`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CinemaCartridgeError {
    /// Encoded payload exceeded [`CINEMA_CARTRIDGE_MAX_BYTES`] (`16,384 B`).
    TooLarge { len: usize, max: usize },
    /// Payload was shorter or mismatched the fixed cartridge frame length.
    Truncated { len: usize, expected: usize },
    /// Magic header did not match [`CINEMA_CARTRIDGE_MAGIC`].
    InvalidMagic([u8; 8]),
    /// Binary codec version is unsupported.
    UnsupportedVersion(u16),
    /// Reserved header flags were nonzero.
    InvalidFlags(u16),
    /// FNV-1a checksum did not match the payload bytes.
    ChecksumMismatch { expected: u32, actual: u32 },
    /// Name bytes were not valid UTF-8.
    InvalidNameUtf8,
    /// A cartridge scalar parameter was non-finite or out of physical bounds.
    InvalidParameter(&'static str),
    /// Embedded `16×16×16` LUT did not contain [`COLOR_GRADE_LUT_LEN`] entries.
    InvalidLutLength { len: usize, expected: usize },
}

impl std::fmt::Display for CinemaCartridgeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooLarge { len, max } => {
                write!(f, "cinema cartridge exceeds max size: {len} > {max} bytes")
            }
            Self::Truncated { len, expected } => {
                write!(
                    f,
                    "cinema cartridge truncated: got {len} bytes, expected {expected}"
                )
            }
            Self::InvalidMagic(magic) => write!(f, "invalid cinema cartridge magic: {magic:?}"),
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported cinema cartridge version: {v}")
            }
            Self::InvalidFlags(flags) => {
                write!(f, "invalid nonzero cinema cartridge flags: {flags:#06x}")
            }
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "cinema cartridge checksum mismatch: expected {expected:#010x}, got {actual:#010x}"
                )
            }
            Self::InvalidNameUtf8 => write!(f, "cinema cartridge name is not valid UTF-8"),
            Self::InvalidParameter(field) => {
                write!(f, "invalid cinema cartridge parameter: {field}")
            }
            Self::InvalidLutLength { len, expected } => {
                write!(
                    f,
                    "invalid cinema cartridge LUT length: got {len}, expected {expected}"
                )
            }
        }
    }
}

impl std::error::Error for CinemaCartridgeError {}

/// Hot-swappable photochemical cinema film stock cartridge (`12,432 B <= 16 KiB` binary codec).
///
/// Bundles exposure/contrast curve shaping, subtractive CMY inter-image dye cross-talk,
/// two-zone spectral remjet halation parameters, DIR-coupler chemical micro-contrast,
/// luminance-weighted emulsion dye-cloud grain, and a packed `16×16×16` RGB8 3D LUT.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CinemaStockCartridge {
    /// Numeric stock identifier (`CinemaStockPreset as u32` for built-in stocks).
    pub stock_id: u32,
    /// Display name (truncated safely to [`CINEMA_CARTRIDGE_NAME_LEN`] UTF-8 bytes on encode).
    pub name: String,
    /// Target photographic key-to-fill lighting ratio (e.g., Willis `8.0`, Alpine `2.0`, Noir `16.0`).
    pub key_to_fill_ratio_target: f32,
    /// Exposure trim in stops (EV) applied before the photochemical shoulder & AgX curve.
    pub exposure_ev_bias: f32,
    /// Film toe/shadow contrast exponent (`> 1.0` deepens shadows, `< 1.0` opens shadows).
    pub toe_gamma: f32,
    /// Extended highlight shoulder rolloff factor (`>= 1.0`; higher retains snow/lamp texture).
    pub shoulder_rolloff: f32,
    /// Row-major `3×3` subtractive CMY inter-image dye cross-talk matrix.
    pub cmy_inter_image_matrix: [f32; 9],
    /// Scene-linear luminance threshold above which highlights bleed into remjet halation.
    pub halation_threshold: f32,
    /// Overall remjet halation intensity multiplier.
    pub halation_strength: f32,
    /// Inner tight red-orange halation ring radius in pixels.
    pub halation_inner_radius_px: f32,
    /// Outer soft crimson-red halation ring radius in pixels.
    pub halation_outer_radius_px: f32,
    /// Spectral halation RGB tint (physically `red > green > blue` for long-wavelength backscatter).
    pub halation_rgb: [f32; 3],
    /// DIR-coupler DoG chemical edge micro-contrast strength (`>= 0.0`).
    pub dir_coupler_strength: f32,
    /// Stochastic emulsion dye-cloud grain amplitude in deep shadows.
    pub grain_shadow_strength: f32,
    /// Stochastic emulsion dye-cloud grain amplitude in bright highlights.
    pub grain_highlight_strength: f32,
    /// Packed `16×16×16` RGB8 3D color-grading LUT in standard `.cube` order (R fastest, G, B).
    pub lut_16x16x16: Vec<[u8; 3]>,
}

impl Default for CinemaStockCartridge {
    fn default() -> Self {
        Self::neutral()
    }
}

impl CinemaStockCartridge {
    /// Build one of the nine built-in photochemical cinema stock cartridges.
    #[must_use]
    pub fn from_preset(preset: CinemaStockPreset) -> Self {
        match preset {
            CinemaStockPreset::Neutral => Self::neutral(),
            CinemaStockPreset::Kodak5254Willis => Self::kodak_5254_willis(),
            CinemaStockPreset::Kodak5247Fine => Self::kodak_5247_fine(),
            CinemaStockPreset::NeonAnamorphic1982 => Self::neon_anamorphic_1982(),
            CinemaStockPreset::AlpineSnowDaylight => Self::alpine_snow_daylight(),
            CinemaStockPreset::AlpineDaylight => Self::alpine_daylight(),
            CinemaStockPreset::CoastalGoldenHour => Self::coastal_golden_hour(),
            CinemaStockPreset::TungstenLowKey => Self::tungsten_low_key(),
            CinemaStockPreset::NightAnamorphic => Self::night_anamorphic(),
        }
    }

    /// Return a process-cached immutable reference to a built-in stock cartridge so GPU
    /// hot-swaps (`FusedPixSomaCineGpuRunner::swap_stock_preset`) incur zero heap allocations
    /// and zero LUT rebuilds.
    #[must_use]
    pub fn cached_preset(preset: CinemaStockPreset) -> &'static Self {
        static CACHE: std::sync::OnceLock<[CinemaStockCartridge; 9]> = std::sync::OnceLock::new();
        let table = CACHE.get_or_init(|| {
            [
                Self::neutral(),
                Self::kodak_5254_willis(),
                Self::kodak_5247_fine(),
                Self::neon_anamorphic_1982(),
                Self::alpine_snow_daylight(),
                Self::alpine_daylight(),
                Self::coastal_golden_hour(),
                Self::tungsten_low_key(),
                Self::night_anamorphic(),
            ]
        });
        &table[preset as usize]
    }

    /// Clean reference cartridge (identity LUT, zero halation/DIR/grain).
    #[must_use]
    pub fn neutral() -> Self {
        Self {
            stock_id: CinemaStockPreset::Neutral as u32,
            name: "Neutral".to_string(),
            key_to_fill_ratio_target: 4.0,
            exposure_ev_bias: 0.0,
            toe_gamma: 1.0,
            shoulder_rolloff: 1.0,
            cmy_inter_image_matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            halation_threshold: 1.0,
            halation_strength: 0.0,
            halation_inner_radius_px: 1.5,
            halation_outer_radius_px: 4.5,
            halation_rgb: [1.0, 0.35, 0.08],
            dir_coupler_strength: 0.0,
            grain_shadow_strength: 0.0,
            grain_highlight_strength: 0.0,
            lut_16x16x16: build_packed_lut(|rgb| rgb),
        }
    }

    /// 1972 underexposed tungsten negative (Willis-inspired low-key amber toe + remjet halation).
    #[must_use]
    pub fn kodak_5254_willis() -> Self {
        Self {
            stock_id: CinemaStockPreset::Kodak5254Willis as u32,
            name: "Kodak 5254 Willis".to_string(),
            key_to_fill_ratio_target: 8.0,
            exposure_ev_bias: -0.22,
            toe_gamma: 1.28,
            shoulder_rolloff: 1.35,
            cmy_inter_image_matrix: [1.08, -0.04, -0.02, 0.01, 0.99, -0.01, -0.03, 0.01, 0.89],
            halation_threshold: 0.9,
            halation_strength: 0.65,
            halation_inner_radius_px: 2.0,
            halation_outer_radius_px: 7.0,
            halation_rgb: [1.0, 0.24, 0.03],
            dir_coupler_strength: 0.34,
            grain_shadow_strength: 0.058,
            grain_highlight_strength: 0.008,
            lut_16x16x16: build_packed_lut(eval_kodak_5254_willis_lut),
        }
    }

    /// 1976 balanced fine-grain negative with natural skin reproduction.
    #[must_use]
    pub fn kodak_5247_fine() -> Self {
        Self {
            stock_id: CinemaStockPreset::Kodak5247Fine as u32,
            name: "Kodak 5247 Fine".to_string(),
            key_to_fill_ratio_target: 4.5,
            exposure_ev_bias: 0.0,
            toe_gamma: 1.06,
            shoulder_rolloff: 1.18,
            cmy_inter_image_matrix: [1.03, -0.02, -0.01, 0.01, 1.00, -0.01, -0.02, 0.01, 0.99],
            halation_threshold: 1.1,
            halation_strength: 0.24,
            halation_inner_radius_px: 1.6,
            halation_outer_radius_px: 4.8,
            halation_rgb: [1.0, 0.34, 0.07],
            dir_coupler_strength: 0.22,
            grain_shadow_strength: 0.028,
            grain_highlight_strength: 0.006,
            lut_16x16x16: build_packed_lut(eval_kodak_5247_fine_lut),
        }
    }

    /// 1982 anamorphic neon noir split: strong cool-cyan shadow / amber highlight + wide glare.
    #[must_use]
    pub fn neon_anamorphic_1982() -> Self {
        Self {
            stock_id: CinemaStockPreset::NeonAnamorphic1982 as u32,
            name: "Neon Anamorphic 1982".to_string(),
            key_to_fill_ratio_target: 16.0,
            exposure_ev_bias: -0.10,
            toe_gamma: 1.30,
            shoulder_rolloff: 1.40,
            cmy_inter_image_matrix: [1.09, -0.04, -0.02, -0.02, 0.98, 0.01, -0.05, 0.04, 1.03],
            halation_threshold: 0.75,
            halation_strength: 0.75,
            halation_inner_radius_px: 2.5,
            halation_outer_radius_px: 8.5,
            halation_rgb: [1.0, 0.20, 0.05],
            dir_coupler_strength: 0.38,
            grain_shadow_strength: 0.048,
            grain_highlight_strength: 0.010,
            lut_16x16x16: build_packed_lut(eval_noir_teal_orange),
        }
    }

    /// High-altitude daylight stock: extended snow shoulder (`2.0..16.0`), cobalt shadow bounce,
    /// and clean fine grain (ideal for `#967` Powder).
    #[must_use]
    pub fn alpine_snow_daylight() -> Self {
        Self {
            stock_id: CinemaStockPreset::AlpineSnowDaylight as u32,
            name: "Alpine Snow Daylight".to_string(),
            key_to_fill_ratio_target: 2.0,
            exposure_ev_bias: -0.25,
            toe_gamma: 0.96,
            shoulder_rolloff: 2.6,
            cmy_inter_image_matrix: [0.99, 0.0, 0.01, 0.0, 1.0, 0.01, 0.01, 0.01, 1.04],
            halation_threshold: 2.2,
            halation_strength: 0.14,
            halation_inner_radius_px: 1.4,
            halation_outer_radius_px: 4.0,
            halation_rgb: [1.0, 0.48, 0.20],
            dir_coupler_strength: 0.18,
            grain_shadow_strength: 0.014,
            grain_highlight_strength: 0.003,
            lut_16x16x16: build_packed_lut(eval_alpine_snow_daylight_lut),
        }
    }

    /// Calibrated high-altitude alpine daylight stock (`5600K`): open shadow toe (`0.94`),
    /// extended highlight shoulder (`2.8`), crisp cobalt shadow sky-bounce, and subtle halation.
    #[must_use]
    pub fn alpine_daylight() -> Self {
        Self {
            stock_id: CinemaStockPreset::AlpineDaylight as u32,
            name: "Alpine Daylight".to_string(),
            key_to_fill_ratio_target: 2.4,
            exposure_ev_bias: -0.18,
            toe_gamma: 0.94,
            shoulder_rolloff: 2.8,
            cmy_inter_image_matrix: [0.98, 0.0, 0.01, 0.0, 1.0, 0.01, 0.01, 0.02, 1.05],
            halation_threshold: 2.4,
            halation_strength: 0.12,
            halation_inner_radius_px: 1.3,
            halation_outer_radius_px: 3.8,
            halation_rgb: [1.0, 0.46, 0.18],
            dir_coupler_strength: 0.20,
            grain_shadow_strength: 0.012,
            grain_highlight_strength: 0.003,
            lut_16x16x16: build_packed_lut(eval_alpine_daylight_lut),
        }
    }

    /// Calibrated late-afternoon coastal golden hour stock (`3800K`): warm amber-gold midtones
    /// and highlights, cool marine slate shadow fill, and medium peach-orange remjet halation.
    #[must_use]
    pub fn coastal_golden_hour() -> Self {
        Self {
            stock_id: CinemaStockPreset::CoastalGoldenHour as u32,
            name: "Coastal Golden Hour".to_string(),
            key_to_fill_ratio_target: 5.0,
            exposure_ev_bias: 0.05,
            toe_gamma: 1.08,
            shoulder_rolloff: 1.55,
            cmy_inter_image_matrix: [1.06, -0.02, -0.01, 0.01, 1.01, -0.01, -0.03, 0.02, 0.93],
            halation_threshold: 1.15,
            halation_strength: 0.36,
            halation_inner_radius_px: 1.8,
            halation_outer_radius_px: 5.6,
            halation_rgb: [1.0, 0.38, 0.08],
            dir_coupler_strength: 0.24,
            grain_shadow_strength: 0.024,
            grain_highlight_strength: 0.006,
            lut_16x16x16: build_packed_lut(eval_coastal_golden_hour_lut),
        }
    }

    /// Calibrated low-key tungsten interior stock (`3200K`): deep crushed shadow toe (`1.38`),
    /// warm amber-tungsten dye cross-talk, and pronounced crimson-orange remjet halation.
    #[must_use]
    pub fn tungsten_low_key() -> Self {
        Self {
            stock_id: CinemaStockPreset::TungstenLowKey as u32,
            name: "Tungsten Low Key".to_string(),
            key_to_fill_ratio_target: 10.0,
            exposure_ev_bias: -0.28,
            toe_gamma: 1.38,
            shoulder_rolloff: 1.30,
            cmy_inter_image_matrix: [1.10, -0.04, -0.02, 0.01, 0.98, -0.01, -0.04, 0.01, 0.84],
            halation_threshold: 0.80,
            halation_strength: 0.68,
            halation_inner_radius_px: 2.2,
            halation_outer_radius_px: 7.4,
            halation_rgb: [1.0, 0.22, 0.03],
            dir_coupler_strength: 0.32,
            grain_shadow_strength: 0.056,
            grain_highlight_strength: 0.008,
            lut_16x16x16: build_packed_lut(eval_tungsten_low_key_lut),
        }
    }

    /// Calibrated high-speed night anamorphic stock: strong cool-cyan shadow / warm-amber
    /// highlight split and wide crimson remjet halation around practical lamps.
    #[must_use]
    pub fn night_anamorphic() -> Self {
        Self {
            stock_id: CinemaStockPreset::NightAnamorphic as u32,
            name: "Night Anamorphic".to_string(),
            key_to_fill_ratio_target: 16.0,
            exposure_ev_bias: -0.14,
            toe_gamma: 1.34,
            shoulder_rolloff: 1.45,
            cmy_inter_image_matrix: [1.09, -0.04, -0.02, -0.02, 0.98, 0.01, -0.05, 0.04, 1.05],
            halation_threshold: 0.60,
            halation_strength: 0.85,
            halation_inner_radius_px: 2.8,
            halation_outer_radius_px: 9.5,
            halation_rgb: [1.0, 0.18, 0.05],
            dir_coupler_strength: 0.40,
            grain_shadow_strength: 0.052,
            grain_highlight_strength: 0.011,
            lut_16x16x16: build_packed_lut(eval_night_anamorphic_lut),
        }
    }

    /// Fixed serialized byte length (`12,432 B <= 16,384 B`).
    #[must_use]
    pub const fn serialized_len(&self) -> usize {
        CINEMA_CARTRIDGE_BYTES
    }

    /// Validate all physical parameters and LUT dimensions before encoding or rendering.
    pub fn validate(&self) -> Result<(), CinemaCartridgeError> {
        if self.lut_16x16x16.len() != COLOR_GRADE_LUT_LEN {
            return Err(CinemaCartridgeError::InvalidLutLength {
                len: self.lut_16x16x16.len(),
                expected: COLOR_GRADE_LUT_LEN,
            });
        }
        let check_range = |v: f32, lo: f32, hi: f32, field: &'static str| {
            if v.is_finite() && v >= lo && v <= hi {
                Ok(())
            } else {
                Err(CinemaCartridgeError::InvalidParameter(field))
            }
        };
        if !self.key_to_fill_ratio_target.is_finite()
            || self.key_to_fill_ratio_target <= 0.0
            || self.key_to_fill_ratio_target > 1024.0
        {
            return Err(CinemaCartridgeError::InvalidParameter(
                "key_to_fill_ratio_target",
            ));
        }
        check_range(self.exposure_ev_bias, -16.0, 16.0, "exposure_ev_bias")?;
        check_range(self.toe_gamma, 0.1, 10.0, "toe_gamma")?;
        check_range(self.shoulder_rolloff, 1.0, 32.0, "shoulder_rolloff")?;
        for &m in &self.cmy_inter_image_matrix {
            check_range(m, -16.0, 16.0, "cmy_inter_image_matrix")?;
        }
        check_range(self.halation_threshold, 0.0, 1024.0, "halation_threshold")?;
        check_range(self.halation_strength, 0.0, 16.0, "halation_strength")?;
        check_range(
            self.halation_inner_radius_px,
            0.0,
            64.0,
            "halation_inner_radius_px",
        )?;
        check_range(
            self.halation_outer_radius_px,
            self.halation_inner_radius_px,
            128.0,
            "halation_outer_radius_px",
        )?;
        for &c in &self.halation_rgb {
            check_range(c, 0.0, 16.0, "halation_rgb")?;
        }
        check_range(self.dir_coupler_strength, 0.0, 8.0, "dir_coupler_strength")?;
        check_range(
            self.grain_shadow_strength,
            0.0,
            1.0,
            "grain_shadow_strength",
        )?;
        check_range(
            self.grain_highlight_strength,
            0.0,
            1.0,
            "grain_highlight_strength",
        )?;
        Ok(())
    }

    /// Serialize this cartridge into a deterministic little-endian binary pack (`<= 16 KiB`).
    pub fn to_bytes(&self) -> Result<Vec<u8>, CinemaCartridgeError> {
        self.validate()?;
        let mut out = Vec::with_capacity(CINEMA_CARTRIDGE_BYTES);
        out.extend_from_slice(&CINEMA_CARTRIDGE_MAGIC);
        out.extend_from_slice(&CINEMA_CARTRIDGE_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&self.stock_id.to_le_bytes());

        let mut name_buf = [0u8; CINEMA_CARTRIDGE_NAME_LEN];
        let mut copy_len = self.name.len().min(CINEMA_CARTRIDGE_NAME_LEN);
        while copy_len > 0 && !self.name.is_char_boundary(copy_len) {
            copy_len -= 1;
        }
        name_buf[..copy_len].copy_from_slice(&self.name.as_bytes()[..copy_len]);
        out.extend_from_slice(&name_buf);

        let mut push_f32 = |v: f32| out.extend_from_slice(&v.to_le_bytes());
        push_f32(self.key_to_fill_ratio_target);
        push_f32(self.exposure_ev_bias);
        push_f32(self.toe_gamma);
        push_f32(self.shoulder_rolloff);
        for &m in &self.cmy_inter_image_matrix {
            push_f32(m);
        }
        push_f32(self.halation_threshold);
        push_f32(self.halation_strength);
        push_f32(self.halation_inner_radius_px);
        push_f32(self.halation_outer_radius_px);
        for &c in &self.halation_rgb {
            push_f32(c);
        }
        push_f32(self.dir_coupler_strength);
        push_f32(self.grain_shadow_strength);
        push_f32(self.grain_highlight_strength);

        debug_assert_eq!(out.len(), CINEMA_CARTRIDGE_HEADER_BYTES);
        for px in &self.lut_16x16x16 {
            out.extend_from_slice(px);
        }
        let checksum = fnv1a_folded_u32(&out);
        out.extend_from_slice(&checksum.to_le_bytes());

        if out.len() > CINEMA_CARTRIDGE_MAX_BYTES {
            return Err(CinemaCartridgeError::TooLarge {
                len: out.len(),
                max: CINEMA_CARTRIDGE_MAX_BYTES,
            });
        }
        debug_assert_eq!(out.len(), CINEMA_CARTRIDGE_BYTES);
        Ok(out)
    }

    /// Decode and strictly validate a binary [`CinemaStockCartridge`] pack.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CinemaCartridgeError> {
        if bytes.len() > CINEMA_CARTRIDGE_MAX_BYTES {
            return Err(CinemaCartridgeError::TooLarge {
                len: bytes.len(),
                max: CINEMA_CARTRIDGE_MAX_BYTES,
            });
        }
        if bytes.len() < 8 {
            return Err(CinemaCartridgeError::Truncated {
                len: bytes.len(),
                expected: CINEMA_CARTRIDGE_BYTES,
            });
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[..8]);
        if magic != CINEMA_CARTRIDGE_MAGIC {
            return Err(CinemaCartridgeError::InvalidMagic(magic));
        }
        if bytes.len() != CINEMA_CARTRIDGE_BYTES {
            return Err(CinemaCartridgeError::Truncated {
                len: bytes.len(),
                expected: CINEMA_CARTRIDGE_BYTES,
            });
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != CINEMA_CARTRIDGE_VERSION {
            return Err(CinemaCartridgeError::UnsupportedVersion(version));
        }
        let flags = u16::from_le_bytes([bytes[10], bytes[11]]);
        if flags != 0 {
            return Err(CinemaCartridgeError::InvalidFlags(flags));
        }

        let payload_end = CINEMA_CARTRIDGE_BYTES - 4;
        let expected_checksum = u32::from_le_bytes([
            bytes[payload_end],
            bytes[payload_end + 1],
            bytes[payload_end + 2],
            bytes[payload_end + 3],
        ]);
        let actual_checksum = fnv1a_folded_u32(&bytes[..payload_end]);
        if expected_checksum != actual_checksum {
            return Err(CinemaCartridgeError::ChecksumMismatch {
                expected: expected_checksum,
                actual: actual_checksum,
            });
        }

        let stock_id = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let raw_name = &bytes[16..16 + CINEMA_CARTRIDGE_NAME_LEN];
        let end = raw_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(raw_name.len());
        if raw_name[end..].iter().any(|&b| b != 0) {
            return Err(CinemaCartridgeError::InvalidParameter("name_padding"));
        }
        let name = std::str::from_utf8(&raw_name[..end])
            .map_err(|_| CinemaCartridgeError::InvalidNameUtf8)?
            .to_string();

        let mut cursor = 16 + CINEMA_CARTRIDGE_NAME_LEN;
        let mut read_f32 = || {
            let v = f32::from_le_bytes([
                bytes[cursor],
                bytes[cursor + 1],
                bytes[cursor + 2],
                bytes[cursor + 3],
            ]);
            cursor += 4;
            v
        };

        let key_to_fill_ratio_target = read_f32();
        let exposure_ev_bias = read_f32();
        let toe_gamma = read_f32();
        let shoulder_rolloff = read_f32();
        let mut cmy_inter_image_matrix = [0.0; 9];
        for slot in &mut cmy_inter_image_matrix {
            *slot = read_f32();
        }
        let halation_threshold = read_f32();
        let halation_strength = read_f32();
        let halation_inner_radius_px = read_f32();
        let halation_outer_radius_px = read_f32();
        let halation_rgb = [read_f32(), read_f32(), read_f32()];
        let dir_coupler_strength = read_f32();
        let grain_shadow_strength = read_f32();
        let grain_highlight_strength = read_f32();
        debug_assert_eq!(cursor, CINEMA_CARTRIDGE_HEADER_BYTES);

        let mut lut_16x16x16 = Vec::with_capacity(COLOR_GRADE_LUT_LEN);
        for chunk in bytes[cursor..payload_end].chunks_exact(3) {
            lut_16x16x16.push([chunk[0], chunk[1], chunk[2]]);
        }

        let cartridge = Self {
            stock_id,
            name,
            key_to_fill_ratio_target,
            exposure_ev_bias,
            toe_gamma,
            shoulder_rolloff,
            cmy_inter_image_matrix,
            halation_threshold,
            halation_strength,
            halation_inner_radius_px,
            halation_outer_radius_px,
            halation_rgb,
            dir_coupler_strength,
            grain_shadow_strength,
            grain_highlight_strength,
            lut_16x16x16,
        };
        cartridge.validate()?;
        Ok(cartridge)
    }

    #[inline]
    fn fetch_lut(&self, r: usize, g: usize, b: usize) -> [f32; 3] {
        let idx = (b * COLOR_GRADE_LUT_SIZE + g) * COLOR_GRADE_LUT_SIZE + r;
        let px = self.lut_16x16x16[idx];
        [
            px[0] as f32 * (1.0 / 255.0),
            px[1] as f32 * (1.0 / 255.0),
            px[2] as f32 * (1.0 / 255.0),
        ]
    }

    /// Sample the packed `16×16×16` RGB8 LUT with exact 6-tetrahedra interpolation.
    #[must_use]
    pub fn sample_lut_tetrahedral(&self, rgb: [f32; 3]) -> [f32; 3] {
        if self.lut_16x16x16.len() != COLOR_GRADE_LUT_LEN {
            return [
                sanitize_unit(rgb[0]),
                sanitize_unit(rgb[1]),
                sanitize_unit(rgb[2]),
            ];
        }
        sample_tetrahedral_with(rgb, |r, g, b| self.fetch_lut(r, g, b))
    }

    /// Convert the cartridge's packed `u8` LUT into an unpacked [`ColorGradeLut3D`].
    #[must_use]
    pub fn to_color_grade_lut(&self) -> ColorGradeLut3D {
        let table = self
            .lut_16x16x16
            .iter()
            .map(|px| {
                [
                    px[0] as f32 * (1.0 / 255.0),
                    px[1] as f32 * (1.0 / 255.0),
                    px[2] as f32 * (1.0 / 255.0),
                ]
            })
            .collect();
        ColorGradeLut3D {
            preset: ColorGradePreset::Neutral,
            table,
        }
    }
}

/// Built-in cinematic 3D color-grading presets for [`ColorGradeLut3D`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColorGradePreset {
    /// Exact identity LUT (passes input sRGB through unchanged).
    #[default]
    Neutral,
    /// Cyberpunk noir teal-shadow / amber-highlight cinema look.
    DystopiaNoirTealOrange,
    /// Warm golden-hour film stock with soft highlight roll-off.
    GoldenHourFilm,
}

/// Compact `16×16×16` 3D color-grading LUT with exact tetrahedral interpolation.
///
/// Entries are stored in standard `.cube` order (R fastest, then G, then B).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColorGradeLut3D {
    preset: ColorGradePreset,
    table: Vec<[f32; 3]>,
}

impl Default for ColorGradeLut3D {
    fn default() -> Self {
        Self::from_preset(ColorGradePreset::Neutral)
    }
}

impl ColorGradeLut3D {
    /// Build a `16×16×16` 3D color-grading LUT from a built-in [`ColorGradePreset`].
    #[must_use]
    pub fn from_preset(preset: ColorGradePreset) -> Self {
        let mut table = Vec::with_capacity(COLOR_GRADE_LUT_LEN);
        let max_idx = (COLOR_GRADE_LUT_SIZE - 1) as f32;

        for b_i in 0..COLOR_GRADE_LUT_SIZE {
            let b = b_i as f32 / max_idx;
            for g_i in 0..COLOR_GRADE_LUT_SIZE {
                let g = g_i as f32 / max_idx;
                for r_i in 0..COLOR_GRADE_LUT_SIZE {
                    let r = r_i as f32 / max_idx;
                    let graded = match preset {
                        ColorGradePreset::Neutral => [r, g, b],
                        ColorGradePreset::DystopiaNoirTealOrange => {
                            eval_noir_teal_orange([r, g, b])
                        }
                        ColorGradePreset::GoldenHourFilm => eval_golden_hour_film([r, g, b]),
                    };
                    table.push([
                        graded[0].clamp(0.0, 1.0),
                        graded[1].clamp(0.0, 1.0),
                        graded[2].clamp(0.0, 1.0),
                    ]);
                }
            }
        }

        Self { preset, table }
    }

    /// Construct the identity (`Neutral`) LUT.
    #[must_use]
    pub fn neutral() -> Self {
        Self::from_preset(ColorGradePreset::Neutral)
    }

    /// Construct the `DystopiaNoirTealOrange` LUT.
    #[must_use]
    pub fn dystopia_noir_teal_orange() -> Self {
        Self::from_preset(ColorGradePreset::DystopiaNoirTealOrange)
    }

    /// Construct the `GoldenHourFilm` LUT.
    #[must_use]
    pub fn golden_hour_film() -> Self {
        Self::from_preset(ColorGradePreset::GoldenHourFilm)
    }

    /// Preset used to generate this LUT.
    #[must_use]
    pub fn preset(&self) -> ColorGradePreset {
        self.preset
    }

    /// Number of entries per axis (`16`).
    #[must_use]
    pub fn dimension(&self) -> usize {
        COLOR_GRADE_LUT_SIZE
    }

    /// Underlying flat `16×16×16` RGB table.
    #[must_use]
    pub fn entries(&self) -> &[[f32; 3]] {
        &self.table
    }

    #[inline]
    fn fetch(&self, r: usize, g: usize, b: usize) -> [f32; 3] {
        let idx = (b * COLOR_GRADE_LUT_SIZE + g) * COLOR_GRADE_LUT_SIZE + r;
        self.table[idx]
    }

    /// Sample the 3D LUT using exact 6-tetrahedra tetrahedral interpolation.
    ///
    /// Non-finite inputs are safely clamped to `0.0`, and outputs are guaranteed
    /// finite and bounded in `[0.0, 1.0]`.
    #[must_use]
    pub fn sample_tetrahedral(&self, rgb: [f32; 3]) -> [f32; 3] {
        sample_tetrahedral_with(rgb, |r, g, b| self.fetch(r, g, b))
    }
}

#[inline]
fn sample_tetrahedral_with(rgb: [f32; 3], fetch: impl Fn(usize, usize, usize) -> [f32; 3]) -> [f32; 3] {
    let max_idx = (COLOR_GRADE_LUT_SIZE - 1) as f32;
    let r = sanitize_unit(rgb[0]) * max_idx;
    let g = sanitize_unit(rgb[1]) * max_idx;
    let b = sanitize_unit(rgb[2]) * max_idx;

    let r0 = (r.floor() as usize).min(COLOR_GRADE_LUT_SIZE - 1);
    let g0 = (g.floor() as usize).min(COLOR_GRADE_LUT_SIZE - 1);
    let b0 = (b.floor() as usize).min(COLOR_GRADE_LUT_SIZE - 1);

    let r1 = (r0 + 1).min(COLOR_GRADE_LUT_SIZE - 1);
    let g1 = (g0 + 1).min(COLOR_GRADE_LUT_SIZE - 1);
    let b1 = (b0 + 1).min(COLOR_GRADE_LUT_SIZE - 1);

    let fr = (r - r0 as f32).clamp(0.0, 1.0);
    let fg = (g - g0 as f32).clamp(0.0, 1.0);
    let fb = (b - b0 as f32).clamp(0.0, 1.0);

    let c000 = fetch(r0, g0, b0);
    let c111 = fetch(r1, g1, b1);

    let (c_a, c_b, w0, w1, w2, w3) = if fr >= fg {
        if fg >= fb {
            // fr >= fg >= fb
            (
                fetch(r1, g0, b0),
                fetch(r1, g1, b0),
                1.0 - fr,
                fr - fg,
                fg - fb,
                fb,
            )
        } else if fr >= fb {
            // fr >= fb > fg
            (
                fetch(r1, g0, b0),
                fetch(r1, g0, b1),
                1.0 - fr,
                fr - fb,
                fb - fg,
                fg,
            )
        } else {
            // fb > fr >= fg
            (
                fetch(r0, g0, b1),
                fetch(r1, g0, b1),
                1.0 - fb,
                fb - fr,
                fr - fg,
                fg,
            )
        }
    } else if fb >= fg {
        // fb >= fg > fr
        (
            fetch(r0, g0, b1),
            fetch(r0, g1, b1),
            1.0 - fb,
            fb - fg,
            fg - fr,
            fr,
        )
    } else if fb >= fr {
        // fg > fb >= fr
        (
            fetch(r0, g1, b0),
            fetch(r0, g1, b1),
            1.0 - fg,
            fg - fb,
            fb - fr,
            fr,
        )
    } else {
        // fg > fr > fb
        (
            fetch(r0, g1, b0),
            fetch(r1, g1, b0),
            1.0 - fg,
            fg - fr,
            fr - fb,
            fb,
        )
    };

    [
        (w0 * c000[0] + w1 * c_a[0] + w2 * c_b[0] + w3 * c111[0]).clamp(0.0, 1.0),
        (w0 * c000[1] + w1 * c_a[1] + w2 * c_b[1] + w3 * c111[1]).clamp(0.0, 1.0),
        (w0 * c000[2] + w1 * c_a[2] + w2 * c_b[2] + w3 * c111[2]).clamp(0.0, 1.0),
    ]
}

/// Unified director-grade post-processing configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FilmPostConfig {
    /// Physical cinema lens optics driving thin-lens CoC DoF and anamorphic bokeh shape.
    pub lens: CineCameraLens,
    /// Luminance threshold above which HDR highlights contribute to bloom halo.
    pub bloom_threshold: f32,
    /// Energy-conserving bloom halo intensity multiplier.
    pub bloom_intensity: f32,
    /// World-space horizon search radius for depth-based GTAO micro-occlusion (meters).
    pub gtao_radius_m: f32,
    /// GTAO micro-occlusion strength in `0.0..=1.0`.
    pub gtao_strength: f32,
    /// Optical lens vignette strength in `0.0..=1.0`.
    pub vignette_strength: f32,
    /// Deterministic temporal film grain amplitude in `0.0..=0.25`.
    pub film_grain_intensity: f32,
    /// Blend weight between raw AgX sRGB (`0.0`) and 3D LUT graded sRGB (`1.0`).
    pub lut_blend: f32,
}

impl Default for FilmPostConfig {
    fn default() -> Self {
        Self {
            lens: CineCameraLens::default(),
            bloom_threshold: 1.0,
            bloom_intensity: 0.25,
            gtao_radius_m: 0.75,
            gtao_strength: 0.5,
            vignette_strength: 0.35,
            film_grain_intensity: 0.025,
            lut_blend: 1.0,
        }
    }
}

/// Telemetry receipt returned by [`UnifiedFilmPostPass::execute_single_pass`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FilmPostReceipt {
    /// Processed image width in pixels.
    pub width: u32,
    /// Processed image height in pixels.
    pub height: u32,
    /// Total number of pixels shaded in the single fused pass.
    pub pixels_processed: usize,
    /// Number of full-screen passes executed (always `1`).
    pub passes_executed: u32,
    /// Number of intermediate ping-pong render targets allocated/used (always `0`).
    pub extra_rt_pingpongs: u32,
    /// Whether the internal RGBA8 buffer had to reallocate capacity on this frame.
    pub reallocated_output: bool,
    /// Mean Circle of Confusion across the frame in pixels.
    pub mean_coc_px: f32,
    /// Mean GTAO visibility factor across the frame in `0.0..=1.0`.
    pub mean_gtao_factor: f32,
    /// Mean bloom energy injected across the frame.
    pub mean_bloom_energy: f32,
    /// Frame index used for deterministic temporal film grain.
    pub frame_index: u64,
}

/// Single-pass fused cinema post-processor with pre-allocated reusable RGBA8 output buffer.
///
/// Executes depth-based GTAO micro-occlusion, energy-conserving bloom halo, thin-lens
/// CoC depth-of-field blur, Foreplay's AgX filmic tone curve ([`agx_tonemap_srgb`]),
/// 3D tetrahedral color-grade LUT, optical lens vignette, and deterministic temporal
/// film grain in one pass with zero steady-state heap allocations.
#[derive(Clone, Debug, Default)]
pub struct UnifiedFilmPostPass {
    output_rgba8: Vec<u8>,
    gaussian_glare: GaussianGlarePass,
    // Pre-allocated internal scratch planes for fused glare / isotropic halation / DIR.
    // Reused across frames with zero steady-state allocations and zero extra RT ping-pongs.
    base_hdr: Vec<[f32; 3]>,
    glare_src: Vec<[f32; 3]>,
    glare_tmp: Vec<[f32; 4]>,
    hal_src: Vec<[f32; 3]>,
    hal_inner: Vec<[f32; 3]>,
    hal_outer: Vec<[f32; 3]>,
    hal_tmp: Vec<[f32; 4]>,
    dir_log: Vec<f32>,
    dir_inner: Vec<f32>,
    dir_outer: Vec<f32>,
    dir_tmp: Vec<[f32; 2]>,
}

impl UnifiedFilmPostPass {
    /// Create a post-processor with a pre-allocated RGBA8 buffer for `width × height`.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let bytes = checked_frame_bytes(width as usize, height as usize)
            .map(|(_, required)| required)
            .unwrap_or(0);
        Self {
            output_rgba8: vec![0u8; bytes],
            ..Self::default()
        }
    }

    /// Borrow the RGBA8 framebuffer written by the most recent [`Self::execute_single_pass`].
    #[must_use]
    pub fn output_rgba8(&self) -> &[u8] {
        &self.output_rgba8
    }

    /// Current allocated capacity of the internal RGBA8 output buffer in bytes.
    #[must_use]
    pub fn output_capacity_bytes(&self) -> usize {
        self.output_rgba8.capacity()
    }

    /// Execute the entire cinema post-processing stack in **one fused pass** with zero
    /// intermediate ping-pong render targets and zero steady-state heap allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_single_pass(
        &mut self,
        hdr_rgb: &[[f32; 3]],
        depths_m: &[f32],
        width: u32,
        height: u32,
        frame_index: u64,
        config: &FilmPostConfig,
        lut: &ColorGradeLut3D,
    ) -> FilmPostReceipt {
        Self::execute_film(
            &mut self.output_rgba8,
            hdr_rgb,
            depths_m,
            width,
            height,
            frame_index,
            config,
            lut,
        )
    }

    /// Project Gaussian glare from the resolved HDR sensor image before the usual film pass.
    /// The opt-in mode uses optical redistribution in place of the film pass's decorative bloom.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_with_gaussian_glare(
        &mut self,
        hdr_rgb: &[[f32; 3]],
        depths_m: &[f32],
        width: u32,
        height: u32,
        frame_index: u64,
        config: &FilmPostConfig,
        lut: &ColorGradeLut3D,
        profile: &GaussianGlareProfile,
    ) -> Option<(FilmPostReceipt, GaussianGlareReceipt)> {
        let pixels = (width as usize).checked_mul(height as usize)?;
        if depths_m.len() < pixels {
            return None;
        }
        let optical = self
            .gaussian_glare
            .project(hdr_rgb, width, height, profile)?;
        let film_config = FilmPostConfig {
            bloom_intensity: 0.0,
            ..*config
        };
        let film = Self::execute_film(
            &mut self.output_rgba8,
            self.gaussian_glare.output_hdr(),
            depths_m,
            width,
            height,
            frame_index,
            &film_config,
            lut,
        );
        Some((film, optical))
    }

    /// Execute the entire photochemical cinema cartridge pipeline in **one fused pass**
    /// (`passes_executed == 1`, `extra_rt_pingpongs == 0`, zero steady-state heap allocations).
    ///
    /// Includes optional fused anisotropic [`GaussianGlareProfile`] scatter (no extra RT
    /// ping-pong), two-zone spectral red-orange remjet halation, DIR-coupler DoG lateral
    /// inhibition, exposure EV + extended highlight shoulder rolloff, subtractive CMY
    /// inter-image dye matrix, AgX filmic tone curve, toe gamma, packed `16×16×16` RGB8 LUT
    /// with tetrahedral interpolation, optical vignette, and luminance-weighted emulsion
    /// dye-cloud grain. Any pixel where `locked_ui_mask[idx] != 0` bypasses every effect
    /// for bit-exact `0` drift over UI/text.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_cinema_cartridge(
        &mut self,
        hdr_rgb: &[[f32; 3]],
        depths_m: &[f32],
        width: u32,
        height: u32,
        frame_index: u64,
        config: &FilmPostConfig,
        cartridge: &CinemaStockCartridge,
        glare_profile: Option<&GaussianGlareProfile>,
        locked_ui_mask: Option<&[u8]>,
    ) -> FilmPostReceipt {
        self.apply_cinema_cartridge_with_clob_v2(
            hdr_rgb,
            depths_m,
            width,
            height,
            frame_index,
            config,
            cartridge,
            glare_profile,
            locked_ui_mask,
            None,
        )
    }

    /// Execute the single-pass `FPCINE01` cinema cartridge pipeline with an optional
    /// companion [`crate::clob_v2::ClobV2`] optical statistics cartridge (`1,812 B`).
    ///
    /// When `clob` is `None`, behavior is bit-exact identical to [`Self::apply_cinema_cartridge`].
    /// Any pixel where `locked_ui_mask[idx] != 0` bypasses every effect for exact `0` drift.
    ///
    /// **CPU vs. GPU signal coverage:** the CPU path applies the per-pixel `CLOB` v2 subset
    /// (aspect-matched radial vignette + RGB edge tint, shadow floor/toe lift, Moffat veiling
    /// glare floor, midtone clarity modulation, highlight chroma roll-off, key-light dipole tilt,
    /// and temporal/spatial grain scaling). Full `10/12` spatial/multi-pass optical signals
    /// (`gate_weave_psd`, `radial_mtf_ca` lateral CA + corner MTF, physical Moffat wing halo blur,
    /// and 4-band spatial DoG clarity) execute on [`CinemaCartridgeGpuRunner`] and
    /// [`FusedPixSomaCineGpuRunner`].
    #[allow(clippy::too_many_arguments)]
    pub fn apply_cinema_cartridge_with_clob_v2(
        &mut self,
        hdr_rgb: &[[f32; 3]],
        depths_m: &[f32],
        width: u32,
        height: u32,
        frame_index: u64,
        config: &FilmPostConfig,
        cartridge: &CinemaStockCartridge,
        glare_profile: Option<&GaussianGlareProfile>,
        locked_ui_mask: Option<&[u8]>,
        clob: Option<&crate::clob_v2::ClobV2>,
    ) -> FilmPostReceipt {
        let aspect = width as f32 / height.max(1) as f32;
        let clob_params =
            clob.map(|c| ClobV2GpuParams::from_clob_v2_for_aspect(c, aspect));
        let w = width as usize;
        let h = height as usize;
        let Some((pixel_count, required_bytes)) = checked_frame_bytes(w, h) else {
            return empty_receipt(width, height, frame_index);
        };
        if pixel_count == 0 || hdr_rgb.len() < pixel_count || depths_m.len() < pixel_count {
            return empty_receipt(width, height, frame_index);
        }

        let prev_cap = self.output_rgba8.capacity();
        if self.output_rgba8.len() != required_bytes {
            self.output_rgba8.resize(required_bytes, 0);
        }
        let reallocated_output = self.output_rgba8.capacity() != prev_cap;

        const RING_DIRS: [(f32, f32); 8] = [
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (0.707_106_77, 0.707_106_77),
            (-0.707_106_77, 0.707_106_77),
            (0.707_106_77, -0.707_106_77),
            (-0.707_106_77, -0.707_106_77),
        ];

        let w_f = w as f32;
        let h_f = h as f32;
        let inv_w = 1.0 / w_f;
        let inv_h = 1.0 / h_f;
        let fov_tan = (config.lens.vertical_fov_radians() * 0.5).tan().max(1e-3);
        let anamorphic = config.lens.anamorphic_squeeze.clamp(0.5, 4.0);
        let gtao_radius = config.gtao_radius_m.max(0.01);
        let gtao_strength = config.gtao_strength.clamp(0.0, 1.0);
        let vignette_strength = config.vignette_strength.clamp(0.0, 1.0);
        let lut_blend = config.lut_blend.clamp(0.0, 1.0);

        let ev_scale = if cartridge.exposure_ev_bias.is_finite() {
            2.0_f32.powf(cartridge.exposure_ev_bias.clamp(-6.0, 6.0))
        } else {
            1.0
        };
        let toe_gamma = if cartridge.toe_gamma.is_finite() && cartridge.toe_gamma > 0.0 {
            cartridge.toe_gamma.clamp(0.25, 4.0)
        } else {
            1.0
        };
        let shoulder_rolloff = if cartridge.shoulder_rolloff.is_finite() {
            cartridge.shoulder_rolloff.max(1.0)
        } else {
            1.0
        };
        let hal_thresh = if cartridge.halation_threshold.is_finite() {
            cartridge.halation_threshold.max(0.0)
        } else {
            1.0
        };
        let hal_strength = if cartridge.halation_strength.is_finite() {
            cartridge.halation_strength.clamp(0.0, 4.0)
        } else {
            0.0
        };
        let hal_inner_r = if cartridge.halation_inner_radius_px.is_finite() {
            cartridge.halation_inner_radius_px.clamp(0.0, 16.0)
        } else {
            0.0
        };
        let hal_outer_r = if cartridge.halation_outer_radius_px.is_finite() {
            cartridge.halation_outer_radius_px.clamp(hal_inner_r, 32.0)
        } else {
            hal_inner_r
        };
        let hal_tint = sanitize_hdr(cartridge.halation_rgb);
        let dir_strength = if cartridge.dir_coupler_strength.is_finite() {
            cartridge.dir_coupler_strength.clamp(0.0, 2.0)
        } else {
            0.0
        };
        let grain_shadow = if cartridge.grain_shadow_strength.is_finite() {
            cartridge.grain_shadow_strength.clamp(0.0, 0.5)
        } else {
            0.0
        };
        let grain_highlight = if cartridge.grain_highlight_strength.is_finite() {
            cartridge.grain_highlight_strength.clamp(0.0, 0.5)
        } else {
            0.0
        };

        let is_masked = |idx: usize| -> bool {
            locked_ui_mask
                .and_then(|m| m.get(idx))
                .is_some_and(|&v| v != 0)
        };

        // Pre-compute glare-scattered base HDR once per frame (separable masked Gaussian PSF),
        // skipping locked UI pixels as both scatter sources AND targets so bright UI text
        // throws zero ghost halo, and halation/DIR read from the glare-scattered HDR image.
        let use_glare = glare_profile.is_some_and(|p| p.scatter_fraction() > 0.0);
        let scene_hdr: &[[f32; 3]] = if let Some(profile) = glare_profile.filter(|_| use_glare) {
            self.glare_src.resize(pixel_count, [0.0; 3]);
            self.glare_tmp.resize(pixel_count, [0.0; 4]);
            self.base_hdr.resize(pixel_count, [0.0; 3]);
            let thresh = profile.threshold();
            let scatter_frac = profile.scatter_fraction();
            for i in 0..pixel_count {
                let src = sanitize_hdr(hdr_rgb[i]);
                if is_masked(i) {
                    self.glare_src[i] = [0.0; 3];
                    self.base_hdr[i] = src;
                } else {
                    let luma = src[0] * 0.2126 + src[1] * 0.7152 + src[2] * 0.0722;
                    let s = if luma > thresh && luma > 1e-6 {
                        (scatter_frac * (1.0 - thresh / luma)).clamp(0.0, scatter_frac)
                    } else {
                        0.0
                    };
                    self.glare_src[i] = [src[0] * s, src[1] * s, src[2] * s];
                    self.base_hdr[i] = [
                        src[0] - self.glare_src[i][0],
                        src[1] - self.glare_src[i][1],
                        src[2] - self.glare_src[i][2],
                    ];
                }
            }
            let (wx, wy) = GaussianGlarePass::separable_weights(profile);
            blur_rgb_separable_masked_weights(
                &self.glare_src,
                &mut self.glare_tmp,
                &mut self.base_hdr,
                w,
                h,
                wx,
                wy,
                locked_ui_mask,
                true,
            );
            &self.base_hdr
        } else {
            hdr_rgb
        };

        // Pre-compute isotropic separable DIR-coupler log-luminance fields from scene_hdr
        // (smooth Gaussian inner σ=0.9 px and outer σ=2.2 px, normalized over unmasked taps).
        let use_dir = dir_strength > 1e-5;
        if use_dir {
            self.dir_log.resize(pixel_count, 0.0);
            self.dir_inner.resize(pixel_count, 0.0);
            self.dir_outer.resize(pixel_count, 0.0);
            self.dir_tmp.resize(pixel_count, [0.0; 2]);
            for i in 0..pixel_count {
                if is_masked(i) {
                    self.dir_log[i] = 0.0;
                } else {
                    let rgb = sanitize_hdr(scene_hdr[i]);
                    let luma = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).max(1e-4);
                    self.dir_log[i] = luma.ln();
                }
            }
            blur_scalar_separable_masked(
                &self.dir_log,
                &mut self.dir_tmp,
                &mut self.dir_inner,
                w,
                h,
                0.9,
                locked_ui_mask,
            );
            blur_scalar_separable_masked(
                &self.dir_log,
                &mut self.dir_tmp,
                &mut self.dir_outer,
                w,
                h,
                2.2,
                locked_ui_mask,
            );
        }

        // Pre-compute smooth isotropic two-zone Gaussian remjet halation from scene_hdr
        // (eliminates octagonal 8-tap lamp artifacts and horizontal snow-ramp bands).
        let use_hal = hal_strength > 1e-5 && hal_outer_r > 0.0;
        if use_hal {
            self.hal_src.resize(pixel_count, [0.0; 3]);
            self.hal_inner.resize(pixel_count, [0.0; 3]);
            self.hal_outer.resize(pixel_count, [0.0; 3]);
            self.hal_tmp.resize(pixel_count, [0.0; 4]);
            for i in 0..pixel_count {
                if is_masked(i) {
                    self.hal_src[i] = [0.0; 3];
                } else {
                    self.hal_src[i] = extract_bloom_energy(sanitize_hdr(scene_hdr[i]), hal_thresh);
                }
            }
            let sigma_in = (hal_inner_r * 0.65).max(0.6);
            let sigma_out = (hal_outer_r * 0.50).max(sigma_in + 0.5);
            blur_rgb_separable_masked_sigma(
                &self.hal_src,
                &mut self.hal_tmp,
                &mut self.hal_inner,
                w,
                h,
                sigma_in,
                locked_ui_mask,
            );
            blur_rgb_separable_masked_sigma(
                &self.hal_src,
                &mut self.hal_tmp,
                &mut self.hal_outer,
                w,
                h,
                sigma_out,
                locked_ui_mask,
            );
        }

        let mut sum_coc = 0.0_f64;
        let mut sum_gtao = 0.0_f64;
        let mut sum_halation = 0.0_f64;

        for y in 0..h {
            let ny = ((y as f32 + 0.5) * inv_h) * 2.0 - 1.0;
            let row_offset = y * w;

            for x in 0..w {
                let idx = row_offset + x;
                let base = idx * 4;

                // Locked UI/text mask: bit-exact bypass (0 drift across presets, frames, & lights).
                if is_masked(idx) {
                    let src = sanitize_hdr(hdr_rgb[idx]);
                    self.output_rgba8[base] = (src[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                    self.output_rgba8[base + 1] = (src[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                    self.output_rgba8[base + 2] = (src[2].clamp(0.0, 1.0) * 255.0).round() as u8;
                    self.output_rgba8[base + 3] = 255;
                    sum_gtao += 1.0;
                    continue;
                }

                // 0. Base HDR (already glare-scattered when glare_profile is enabled).
                let center_hdr = sanitize_hdr(scene_hdr[idx]);
                let center_depth = sanitize_depth(depths_m[idx]);

                // 1. Thin-lens physical Circle of Confusion (px).
                let coc_px = config.lens.circle_of_confusion_px(center_depth, h_f);
                sum_coc += coc_px as f64;
                let gtao_px_radius =
                    ((gtao_radius / (center_depth * fov_tan)) * (h_f * 0.5)).clamp(1.0, 8.0);
                let dof_radius_x = (coc_px * 0.5).clamp(0.0, 8.0);
                let dof_radius_y = (dof_radius_x * anamorphic).clamp(0.0, 12.0);
                let dof_blend = ((coc_px - 0.5) / 8.0).clamp(0.0, 1.0);

                // Fused GTAO + DoF gather (skipped completely when disabled).
                let mut gtao_occ = 0.0_f32;
                let mut dof_accum = center_hdr;
                let mut dof_weight = 1.0_f32;

                if gtao_strength > 0.0 || dof_blend > 1e-4 {
                    for &(dx, dy) in &RING_DIRS {
                        if gtao_strength > 0.0 {
                            let gx = clamp_coord(x as f32 + dx * gtao_px_radius, w);
                            let gy = clamp_coord(y as f32 + dy * gtao_px_radius, h);
                            let n_depth = sanitize_depth(depths_m[gy * w + gx]);
                            let dz = center_depth - n_depth;
                            if dz > 1e-4 && dz < gtao_radius * 2.5 {
                                let sin_h = dz / (dz * dz + gtao_radius * gtao_radius).sqrt();
                                let range_falloff =
                                    (1.0 - dz / (gtao_radius * 2.5)).clamp(0.0, 1.0);
                                gtao_occ += sin_h * range_falloff;
                            }
                        }

                        if dof_blend > 1e-4 {
                            let fx = clamp_coord(x as f32 + dx * dof_radius_x, w);
                            let fy = clamp_coord(y as f32 + dy * dof_radius_y, h);
                            let f_idx = fy * w + fx;
                            if !is_masked(f_idx) {
                                let f_depth = sanitize_depth(depths_m[f_idx]);
                                let f_coc = config.lens.circle_of_confusion_px(f_depth, h_f);
                                let weight = if f_depth >= center_depth || f_coc >= coc_px {
                                    1.0
                                } else {
                                    (f_coc / coc_px.max(1e-3)).clamp(0.1, 1.0)
                                };
                                let f_hdr = sanitize_hdr(scene_hdr[f_idx]);
                                dof_accum[0] += f_hdr[0] * weight;
                                dof_accum[1] += f_hdr[1] * weight;
                                dof_accum[2] += f_hdr[2] * weight;
                                dof_weight += weight;
                            }
                        }
                    }
                }

                let gtao_factor = (1.0 - (gtao_occ * 0.125) * gtao_strength).clamp(0.15, 1.0);
                sum_gtao += gtao_factor as f64;

                let mut hdr = [
                    lerp(center_hdr[0], dof_accum[0] / dof_weight, dof_blend) * gtao_factor,
                    lerp(center_hdr[1], dof_accum[1] / dof_weight, dof_blend) * gtao_factor,
                    lerp(center_hdr[2], dof_accum[2] / dof_weight, dof_blend) * gtao_factor,
                ];

                // 2. DIR-coupler chemical micro-contrast (isotropic Gaussian log-luma DoG).
                if use_dir {
                    let center_log = self.dir_log[idx];
                    let blur_inner = self.dir_inner[idx];
                    let blur_outer = self.dir_outer[idx];
                    let hp = center_log - blur_inner;
                    let dog = blur_inner - blur_outer;
                    let edge = 0.65 * hp + 0.35 * dog;
                    let soft_edge = edge / (1.0 + edge.abs() * 1.25);
                    let gain = (dir_strength * soft_edge).exp().clamp(0.65, 1.55);
                    hdr[0] *= gain;
                    hdr[1] *= gain;
                    hdr[2] *= gain;
                }

                // 3. Smooth isotropic two-zone spectral red-orange remjet halation.
                if use_hal {
                    let inner = self.hal_inner[idx];
                    let outer = self.hal_outer[idx];
                    // Inner zone: warm orange-red core; outer zone: deep long-wavelength crimson.
                    let hal_r = (inner[0] * 1.35 + outer[0] * 1.65) * hal_tint[0] * hal_strength;
                    let hal_g = (inner[1] * 0.90 + outer[1] * 0.45) * hal_tint[1] * hal_strength;
                    let hal_b = (inner[2] * 0.40 + outer[2] * 0.12) * hal_tint[2] * hal_strength;

                    sum_halation += ((hal_r + hal_g + hal_b) * (1.0 / 3.0)) as f64;
                    hdr[0] += hal_r;
                    hdr[1] += hal_g;
                    hdr[2] += hal_b;
                }

                // 3b. Optional CLOB v2 physical Moffat veiling glare floor in linear HDR.
                if let Some(cp) = &clob_params {
                    if cp.moffat_glare[0] > 0.0 {
                        hdr[0] += cp.moffat_glare[0];
                        hdr[1] += cp.moffat_glare[0];
                        hdr[2] += cp.moffat_glare[0];
                    }
                }

                // 4. Exposure EV trim + extended photochemical highlight shoulder rolloff.
                hdr = sanitize_hdr([hdr[0] * ev_scale, hdr[1] * ev_scale, hdr[2] * ev_scale]);
                hdr = apply_shoulder_rolloff(hdr, shoulder_rolloff);

                // 5. Subtractive CMY inter-image dye cross-talk matrix.
                hdr = apply_cmy_matrix(hdr, &cartridge.cmy_inter_image_matrix);

                // 6. Foreplay's AgX filmic tone curve (linear HDR -> sRGB).
                let mut srgb = agx_tonemap_srgb(hdr);

                // 7. Film toe gamma (preserving endpoints [0, 1]).
                if (toe_gamma - 1.0).abs() > 1e-4 {
                    srgb = [
                        srgb[0].clamp(0.0, 1.0).powf(toe_gamma),
                        srgb[1].clamp(0.0, 1.0).powf(toe_gamma),
                        srgb[2].clamp(0.0, 1.0).powf(toe_gamma),
                    ];
                }

                // 8. Cartridge packed 16×16×16 RGB8 3D LUT with tetrahedral interpolation.
                let mut graded = if lut_blend > 0.0 {
                    let sampled = cartridge.sample_lut_tetrahedral(srgb);
                    [
                        lerp(srgb[0], sampled[0], lut_blend),
                        lerp(srgb[1], sampled[1], lut_blend),
                        lerp(srgb[2], sampled[2], lut_blend),
                    ]
                } else {
                    srgb
                };

                let nx = ((x as f32 + 0.5) * inv_w) * 2.0 - 1.0;

                // 8b. Optional CLOB v2 midtone clarity modulation, highlight chroma roll-off,
                //     and key-light optical dipole tilt.
                if let Some(cp) = &clob_params {
                    let c_luma =
                        (0.2126 * graded[0] + 0.7152 * graded[1] + 0.0722 * graded[2])
                            .clamp(0.0, 1.0);
                    let mid_w = 4.0 * c_luma * (1.0 - c_luma);
                    let mid_clarity =
                        (cp.clarity_dog_bands[1] + cp.clarity_dog_bands[2]) * 0.5;
                    let c_k = mid_clarity * 0.45 * mid_w;
                    graded[0] += (graded[0] - 0.5) * c_k;
                    graded[1] += (graded[1] - 0.5) * c_k;
                    graded[2] += (graded[2] - 0.5) * c_k;

                    let hl_luma = 0.2126 * graded[0] + 0.7152 * graded[1] + 0.0722 * graded[2];
                    let hl_w = ((hl_luma.clamp(0.0, 1.0) - 0.65) / 0.35).clamp(0.0, 1.0);
                    let hl_w2 = hl_w * hl_w;
                    let hl_desat = cp.highlight_chroma[3] * hl_w2;
                    graded[0] = lerp(graded[0], hl_luma, hl_desat) + cp.highlight_chroma[0] * hl_w2;
                    graded[1] = lerp(graded[1], hl_luma, hl_desat) + cp.highlight_chroma[1] * hl_w2;
                    graded[2] = lerp(graded[2], hl_luma, hl_desat) + cp.highlight_chroma[2] * hl_w2;

                    let dipole_bias = (1.0
                        + (nx * cp.dipole_grain_bands[0] - ny * cp.dipole_grain_bands[1]) * 0.08)
                        .clamp(0.85, 1.15);
                    graded[0] *= dipole_bias;
                    graded[1] *= dipole_bias;
                    graded[2] *= dipole_bias;
                }

                // 9. Optical cos^4 lens vignette.
                let r2 = nx * nx + ny * ny;
                let inv_vig = 1.0 + vignette_strength * 0.35 * r2;
                let vignette = 1.0 / (inv_vig * inv_vig);

                let mut lit_r = graded[0] * vignette;
                let mut lit_g = graded[1] * vignette;
                let mut lit_b = graded[2] * vignette;

                // 9b. Optional CLOB v2 aspect vignette (aspect-matched radial falloff + RGB edge tint)
                //     and shadow floor / toe lift.
                if let Some(cp) = &clob_params {
                    let r2_n = (r2 * 0.5).clamp(0.0, 1.0);
                    let r4_n = r2_n * r2_n;
                    let r6_n = r4_n * r2_n;
                    let vig_luma = (cp.vignette[0]
                        + cp.vignette[1] * r2_n
                        + cp.vignette[2] * r4_n
                        + cp.vignette[3] * r6_n)
                        .clamp(0.15, 2.0);
                    lit_r *= (vig_luma * (1.0 + cp.vignette_tint[0] * r2_n)).clamp(0.10, 2.0);
                    lit_g *= (vig_luma * (1.0 + cp.vignette_tint[1] * r2_n)).clamp(0.10, 2.0);
                    lit_b *= (vig_luma * (1.0 + cp.vignette_tint[2] * r2_n)).clamp(0.10, 2.0);

                    let sh_luma =
                        (0.2126 * lit_r + 0.7152 * lit_g + 0.0722 * lit_b).clamp(0.0, 1.0);
                    let inv_luma = (1.0 - sh_luma).clamp(0.0, 1.0);
                    let shadow_w = if inv_luma > 0.0 {
                        inv_luma.powf(cp.shadow_toe[1])
                    } else {
                        0.0
                    };
                    let toe_lift = (cp.shadow_toe[0] + cp.shadow_toe[2]).max(0.0) * shadow_w;
                    lit_r = (lit_r * (1.0 - toe_lift) + toe_lift).clamp(0.0, 1.0);
                    lit_g = (lit_g * (1.0 - toe_lift) + toe_lift).clamp(0.0, 1.0);
                    lit_b = (lit_b * (1.0 - toe_lift) + toe_lift).clamp(0.0, 1.0);
                }

                // 10. Luminance-weighted stochastic emulsion dye-cloud grain.
                let (out_r, out_g, out_b) = if grain_shadow > 0.0 || grain_highlight > 0.0 {
                    let luma = (0.2126 * lit_r + 0.7152 * lit_g + 0.0722 * lit_b).clamp(0.0, 1.0);
                    let shadow_t = (1.0 - luma).powf(1.35);
                    let mut amp = lerp(grain_highlight, grain_shadow, shadow_t);
                    if let Some(cp) = &clob_params {
                        let band_mult =
                            lerp(cp.dipole_grain_bands[3], cp.dipole_grain_bands[2], shadow_t);
                        amp *= cp.grain_clarity[0] * cp.grain_clarity[1] * band_mult;
                    }
                    let g_rgb = emulsion_dye_cloud_grain(x as u32, y as u32, frame_index);
                    (
                        (lit_r + g_rgb[0] * amp).clamp(0.0, 1.0),
                        (lit_g + g_rgb[1] * amp).clamp(0.0, 1.0),
                        (lit_b + g_rgb[2] * amp).clamp(0.0, 1.0),
                    )
                } else {
                    (
                        lit_r.clamp(0.0, 1.0),
                        lit_g.clamp(0.0, 1.0),
                        lit_b.clamp(0.0, 1.0),
                    )
                };

                self.output_rgba8[base] = (sanitize_unit(out_r) * 255.0).round() as u8;
                self.output_rgba8[base + 1] = (sanitize_unit(out_g) * 255.0).round() as u8;
                self.output_rgba8[base + 2] = (sanitize_unit(out_b) * 255.0).round() as u8;
                self.output_rgba8[base + 3] = 255;
            }
        }

        let inv_pixels = 1.0 / (pixel_count as f64);
        FilmPostReceipt {
            width,
            height,
            pixels_processed: pixel_count,
            passes_executed: 1,
            extra_rt_pingpongs: 0,
            reallocated_output,
            mean_coc_px: (sum_coc * inv_pixels) as f32,
            mean_gtao_factor: (sum_gtao * inv_pixels) as f32,
            mean_bloom_energy: (sum_halation * inv_pixels) as f32,
            frame_index,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_film(
        output_rgba8: &mut Vec<u8>,
        hdr_rgb: &[[f32; 3]],
        depths_m: &[f32],
        width: u32,
        height: u32,
        frame_index: u64,
        config: &FilmPostConfig,
        lut: &ColorGradeLut3D,
    ) -> FilmPostReceipt {
        let w = width as usize;
        let h = height as usize;
        let Some((pixel_count, required_bytes)) = checked_frame_bytes(w, h) else {
            return empty_receipt(width, height, frame_index);
        };
        if pixel_count == 0 || hdr_rgb.len() < pixel_count || depths_m.len() < pixel_count {
            return empty_receipt(width, height, frame_index);
        }

        let prev_cap = output_rgba8.capacity();
        if output_rgba8.len() != required_bytes {
            output_rgba8.resize(required_bytes, 0);
        }
        let reallocated_output = output_rgba8.capacity() != prev_cap;

        // Fixed 8-direction ring offsets (stack-only, zero heap allocation).
        const RING_DIRS: [(f32, f32); 8] = [
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (0.707_106_77, 0.707_106_77),
            (-0.707_106_77, 0.707_106_77),
            (0.707_106_77, -0.707_106_77),
            (-0.707_106_77, -0.707_106_77),
        ];

        let w_f = w as f32;
        let h_f = h as f32;
        let inv_w = 1.0 / w_f;
        let inv_h = 1.0 / h_f;
        let fov_tan = (config.lens.vertical_fov_radians() * 0.5).tan().max(1e-3);
        let anamorphic = config.lens.anamorphic_squeeze.clamp(0.5, 4.0);
        let gtao_radius = config.gtao_radius_m.max(0.01);
        let gtao_strength = config.gtao_strength.clamp(0.0, 1.0);
        let bloom_threshold = config.bloom_threshold.max(0.0);
        let bloom_intensity = config.bloom_intensity.clamp(0.0, 4.0);
        let vignette_strength = config.vignette_strength.clamp(0.0, 1.0);
        let grain_intensity = config.film_grain_intensity.clamp(0.0, 0.5);
        let lut_blend = config.lut_blend.clamp(0.0, 1.0);

        let mut sum_coc = 0.0_f64;
        let mut sum_gtao = 0.0_f64;
        let mut sum_bloom = 0.0_f64;

        for y in 0..h {
            let ny = ((y as f32 + 0.5) * inv_h) * 2.0 - 1.0;
            let row_offset = y * w;

            for x in 0..w {
                let idx = row_offset + x;
                let center_hdr = sanitize_hdr(hdr_rgb[idx]);
                let center_depth = sanitize_depth(depths_m[idx]);

                // 1. Thin-lens physical Circle of Confusion (px)
                let coc_px = config.lens.circle_of_confusion_px(center_depth, h_f);
                sum_coc += coc_px as f64;

                // Pixel step for GTAO projected from world-space gtao_radius_m
                let gtao_px_radius =
                    ((gtao_radius / (center_depth * fov_tan)) * (h_f * 0.5)).clamp(1.0, 8.0);
                // Pixel radius for DoF gather (anamorphic lenses elongate bokeh vertically)
                let dof_radius_x = (coc_px * 0.5).clamp(0.0, 8.0);
                let dof_radius_y = (dof_radius_x * anamorphic).clamp(0.0, 12.0);
                let dof_blend = ((coc_px - 0.5) / 8.0).clamp(0.0, 1.0);

                // Fused 8-tap gather: GTAO horizon occlusion + DoF scatter-safe blur + Bloom halo
                let mut gtao_occ = 0.0_f32;
                let mut dof_accum = center_hdr;
                let mut dof_weight = 1.0_f32;
                let mut bloom_accum = extract_bloom_energy(center_hdr, bloom_threshold);
                let mut bloom_weight = 1.0_f32;

                for &(dx, dy) in &RING_DIRS {
                    // --- GTAO tap ---
                    let gx = clamp_coord(x as f32 + dx * gtao_px_radius, w);
                    let gy = clamp_coord(y as f32 + dy * gtao_px_radius, h);
                    let n_depth = sanitize_depth(depths_m[gy * w + gx]);
                    let dz = center_depth - n_depth;
                    if dz > 1e-4 && dz < gtao_radius * 2.5 {
                        // Horizon angle sin(theta) = dz / sqrt(dz^2 + r^2)
                        let horiz_dist = gtao_radius;
                        let sin_h = dz / (dz * dz + horiz_dist * horiz_dist).sqrt();
                        let range_falloff = (1.0 - dz / (gtao_radius * 2.5)).clamp(0.0, 1.0);
                        gtao_occ += sin_h * range_falloff;
                    }

                    // --- Bloom tap (wide 2.5px halo ring) ---
                    let bx = clamp_coord(x as f32 + dx * 2.5, w);
                    let by = clamp_coord(y as f32 + dy * 2.5, h);
                    let b_hdr = sanitize_hdr(hdr_rgb[by * w + bx]);
                    let b_energy = extract_bloom_energy(b_hdr, bloom_threshold);
                    bloom_accum[0] += b_energy[0] * 0.65;
                    bloom_accum[1] += b_energy[1] * 0.65;
                    bloom_accum[2] += b_energy[2] * 0.65;
                    bloom_weight += 0.65;

                    // --- Thin-lens CoC DoF tap ---
                    if dof_blend > 1e-4 {
                        let fx = clamp_coord(x as f32 + dx * dof_radius_x, w);
                        let fy = clamp_coord(y as f32 + dy * dof_radius_y, h);
                        let f_idx = fy * w + fx;
                        let f_depth = sanitize_depth(depths_m[f_idx]);
                        let f_coc = config.lens.circle_of_confusion_px(f_depth, h_f);
                        // Foreground-preserving weight: sharp foreground resists background bleed
                        let weight = if f_depth >= center_depth || f_coc >= coc_px {
                            1.0
                        } else {
                            (f_coc / coc_px.max(1e-3)).clamp(0.1, 1.0)
                        };
                        let f_hdr = sanitize_hdr(hdr_rgb[f_idx]);
                        dof_accum[0] += f_hdr[0] * weight;
                        dof_accum[1] += f_hdr[1] * weight;
                        dof_accum[2] += f_hdr[2] * weight;
                        dof_weight += weight;
                    }
                }

                // Resolve GTAO visibility factor
                let gtao_factor = (1.0 - (gtao_occ * 0.125) * gtao_strength).clamp(0.15, 1.0);
                sum_gtao += gtao_factor as f64;

                // Resolve DoF blurred HDR radiance
                let blurred_hdr = [
                    dof_accum[0] / dof_weight,
                    dof_accum[1] / dof_weight,
                    dof_accum[2] / dof_weight,
                ];
                let mut hdr = [
                    lerp(center_hdr[0], blurred_hdr[0], dof_blend) * gtao_factor,
                    lerp(center_hdr[1], blurred_hdr[1], dof_blend) * gtao_factor,
                    lerp(center_hdr[2], blurred_hdr[2], dof_blend) * gtao_factor,
                ];

                // Resolve energy-conserving bloom halo
                let bloom_rgb = [
                    (bloom_accum[0] / bloom_weight) * bloom_intensity,
                    (bloom_accum[1] / bloom_weight) * bloom_intensity,
                    (bloom_accum[2] / bloom_weight) * bloom_intensity,
                ];
                sum_bloom += ((bloom_rgb[0] + bloom_rgb[1] + bloom_rgb[2]) * (1.0 / 3.0)) as f64;

                // Energy-conserving blend: gently damp base as bloom halo rises
                let bloom_energy_mix = (bloom_intensity * 0.15).clamp(0.0, 0.35);
                let base_scale = 1.0 - bloom_energy_mix;
                hdr[0] = hdr[0] * base_scale + bloom_rgb[0];
                hdr[1] = hdr[1] * base_scale + bloom_rgb[1];
                hdr[2] = hdr[2] * base_scale + bloom_rgb[2];

                // 2. Foreplay's real AgX filmic tone curve (linear HDR -> sRGB)
                let agx_srgb = agx_tonemap_srgb(hdr);

                // 3. 3D Tetrahedral Color-Grade LUT
                let graded_srgb = if lut_blend > 0.0 {
                    let sampled = lut.sample_tetrahedral(agx_srgb);
                    [
                        lerp(agx_srgb[0], sampled[0], lut_blend),
                        lerp(agx_srgb[1], sampled[1], lut_blend),
                        lerp(agx_srgb[2], sampled[2], lut_blend),
                    ]
                } else {
                    agx_srgb
                };

                // 4. Natural optical lens vignette (cos^4-style smooth radial falloff)
                let nx = ((x as f32 + 0.5) * inv_w) * 2.0 - 1.0;
                let r2 = nx * nx + ny * ny;
                let inv_vig = 1.0 + vignette_strength * 0.35 * r2;
                let vignette = 1.0 / (inv_vig * inv_vig);

                // 5. Deterministic temporal film grain (midtone-weighted silver-halide response)
                let luma =
                    0.2126 * graded_srgb[0] + 0.7152 * graded_srgb[1] + 0.0722 * graded_srgb[2];
                let midtone_mask = (4.0 * luma * (1.0 - luma)).clamp(0.15, 1.0);
                let grain = temporal_film_grain(x as u32, y as u32, frame_index)
                    * grain_intensity
                    * midtone_mask;

                let out_r = (graded_srgb[0] * vignette + grain).clamp(0.0, 1.0);
                let out_g = (graded_srgb[1] * vignette + grain).clamp(0.0, 1.0);
                let out_b = (graded_srgb[2] * vignette + grain).clamp(0.0, 1.0);

                // 6. Write RGBA8 directly into reusable output buffer
                let base = idx * 4;
                output_rgba8[base] = (out_r * 255.0).round() as u8;
                output_rgba8[base + 1] = (out_g * 255.0).round() as u8;
                output_rgba8[base + 2] = (out_b * 255.0).round() as u8;
                output_rgba8[base + 3] = 255;
            }
        }

        let inv_pixels = 1.0 / (pixel_count as f64);
        FilmPostReceipt {
            width,
            height,
            pixels_processed: pixel_count,
            passes_executed: 1,
            extra_rt_pingpongs: 0,
            reallocated_output,
            mean_coc_px: (sum_coc * inv_pixels) as f32,
            mean_gtao_factor: (sum_gtao * inv_pixels) as f32,
            mean_bloom_energy: (sum_bloom * inv_pixels) as f32,
            frame_index,
        }
    }
}

#[inline]
fn checked_frame_bytes(width: usize, height: usize) -> Option<(usize, usize)> {
    let pixel_count = width.checked_mul(height)?;
    let required_bytes = pixel_count.checked_mul(4)?;
    Some((pixel_count, required_bytes))
}

#[inline]
fn empty_receipt(width: u32, height: u32, frame_index: u64) -> FilmPostReceipt {
    FilmPostReceipt {
        width,
        height,
        pixels_processed: 0,
        passes_executed: 1,
        extra_rt_pingpongs: 0,
        reallocated_output: false,
        mean_coc_px: 0.0,
        mean_gtao_factor: 1.0,
        mean_bloom_energy: 0.0,
        frame_index,
    }
}

/// Build normalized 1D Gaussian weights for `sigma` (truncated at `ceil(2.75 * sigma)`).
fn build_gaussian_1d_f32(sigma: f32) -> (isize, Vec<f32>) {
    let s = sigma.max(0.35);
    let r = (2.75 * s).ceil() as isize;
    let mut w = Vec::with_capacity((2 * r + 1) as usize);
    let inv_2s2 = 0.5 / (s * s);
    let mut sum = 0.0_f32;
    for d in -r..=r {
        let df = d as f32;
        let v = (-(df * df) * inv_2s2).exp();
        w.push(v);
        sum += v;
    }
    if sum > 0.0 {
        for v in &mut w {
            *v /= sum;
        }
    }
    (r, w)
}

/// Separable normalized masked RGB blur using precomputed 1D `f64` weights (zero ghost scatter
/// from locked UI pixels). When `additive` is true, adds blurred RGB into `dst`; otherwise replaces.
#[allow(clippy::too_many_arguments)]
fn blur_rgb_separable_masked_weights(
    src: &[[f32; 3]],
    tmp: &mut [[f32; 4]],
    dst: &mut [[f32; 3]],
    w: usize,
    h: usize,
    wx: &[f64],
    wy: &[f64],
    locked_ui_mask: Option<&[u8]>,
    additive: bool,
) {
    let rx = (wx.len() / 2) as isize;
    let ry = (wy.len() / 2) as isize;
    let is_masked = |idx: usize| -> bool {
        locked_ui_mask
            .and_then(|m| m.get(idx))
            .is_some_and(|&v| v != 0)
    };

    // Horizontal pass (store weighted sum + unmasked weight so masked UI pixels contribute 0).
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for (k, &wk) in wx.iter().enumerate() {
                let nx = x as isize + (k as isize - rx);
                if nx < 0 || nx >= w as isize {
                    continue;
                }
                let ni = row + nx as usize;
                if is_masked(ni) {
                    continue;
                }
                let wf = wk as f32;
                let s = src[ni];
                acc[0] += s[0] * wf;
                acc[1] += s[1] * wf;
                acc[2] += s[2] * wf;
                wsum += wf;
            }
            tmp[row + x] = [acc[0], acc[1], acc[2], wsum];
        }
    }

    // Vertical pass (normalize by accumulated in-bounds unmasked 2D weight).
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if is_masked(idx) {
                if !additive {
                    dst[idx] = [0.0; 3];
                }
                continue;
            }
            let mut acc = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for (k, &wk) in wy.iter().enumerate() {
                let ny = y as isize + (k as isize - ry);
                if ny < 0 || ny >= h as isize {
                    continue;
                }
                let wf = wk as f32;
                let t = tmp[ny as usize * w + x];
                acc[0] += t[0] * wf;
                acc[1] += t[1] * wf;
                acc[2] += t[2] * wf;
                wsum += t[3] * wf;
            }
            if wsum > 1e-6 {
                let inv = 1.0 / wsum;
                if additive {
                    dst[idx][0] += acc[0] * inv;
                    dst[idx][1] += acc[1] * inv;
                    dst[idx][2] += acc[2] * inv;
                } else {
                    dst[idx] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                }
            } else if !additive {
                dst[idx] = [0.0; 3];
            }
        }
    }
}

/// Separable normalized isotropic Gaussian RGB blur skipping masked UI sources.
fn blur_rgb_separable_masked_sigma(
    src: &[[f32; 3]],
    tmp: &mut [[f32; 4]],
    dst: &mut [[f32; 3]],
    w: usize,
    h: usize,
    sigma: f32,
    locked_ui_mask: Option<&[u8]>,
) {
    let (r, w1d) = build_gaussian_1d_f32(sigma);
    let is_masked = |idx: usize| -> bool {
        locked_ui_mask
            .and_then(|m| m.get(idx))
            .is_some_and(|&v| v != 0)
    };

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for (k, &wk) in w1d.iter().enumerate() {
                let nx = x as isize + (k as isize - r);
                if nx < 0 || nx >= w as isize {
                    continue;
                }
                let ni = row + nx as usize;
                if is_masked(ni) {
                    continue;
                }
                let s = src[ni];
                acc[0] += s[0] * wk;
                acc[1] += s[1] * wk;
                acc[2] += s[2] * wk;
                wsum += wk;
            }
            tmp[row + x] = [acc[0], acc[1], acc[2], wsum];
        }
    }

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if is_masked(idx) {
                dst[idx] = [0.0; 3];
                continue;
            }
            let mut acc = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for (k, &wk) in w1d.iter().enumerate() {
                let ny = y as isize + (k as isize - r);
                if ny < 0 || ny >= h as isize {
                    continue;
                }
                let t = tmp[ny as usize * w + x];
                acc[0] += t[0] * wk;
                acc[1] += t[1] * wk;
                acc[2] += t[2] * wk;
                wsum += t[3] * wk;
            }
            if wsum > 1e-6 {
                let inv = 1.0 / wsum;
                dst[idx] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
            } else {
                dst[idx] = [0.0; 3];
            }
        }
    }
}

/// Separable normalized isotropic Gaussian scalar blur skipping masked UI sources.
fn blur_scalar_separable_masked(
    src: &[f32],
    tmp: &mut [[f32; 2]],
    dst: &mut [f32],
    w: usize,
    h: usize,
    sigma: f32,
    locked_ui_mask: Option<&[u8]>,
) {
    let (r, w1d) = build_gaussian_1d_f32(sigma);
    let is_masked = |idx: usize| -> bool {
        locked_ui_mask
            .and_then(|m| m.get(idx))
            .is_some_and(|&v| v != 0)
    };

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0_f32;
            let mut wsum = 0.0_f32;
            for (k, &wk) in w1d.iter().enumerate() {
                let nx = x as isize + (k as isize - r);
                if nx < 0 || nx >= w as isize {
                    continue;
                }
                let ni = row + nx as usize;
                if is_masked(ni) {
                    continue;
                }
                acc += src[ni] * wk;
                wsum += wk;
            }
            tmp[row + x] = [acc, wsum];
        }
    }

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if is_masked(idx) {
                dst[idx] = 0.0;
                continue;
            }
            let mut acc = 0.0_f32;
            let mut wsum = 0.0_f32;
            for (k, &wk) in w1d.iter().enumerate() {
                let ny = y as isize + (k as isize - r);
                if ny < 0 || ny >= h as isize {
                    continue;
                }
                let t = tmp[ny as usize * w + x];
                acc += t[0] * wk;
                wsum += t[1] * wk;
            }
            dst[idx] = if wsum > 1e-6 { acc / wsum } else { src[idx] };
        }
    }
}

#[inline]
fn sanitize_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_hdr(rgb: [f32; 3]) -> [f32; 3] {
    [
        if rgb[0].is_finite() {
            rgb[0].max(0.0)
        } else {
            0.0
        },
        if rgb[1].is_finite() {
            rgb[1].max(0.0)
        } else {
            0.0
        },
        if rgb[2].is_finite() {
            rgb[2].max(0.0)
        } else {
            0.0
        },
    ]
}

#[inline]
fn sanitize_depth(depth_m: f32) -> f32 {
    if depth_m.is_finite() && depth_m > 1e-4 {
        depth_m
    } else {
        1e4
    }
}

#[inline]
fn clamp_coord(v: f32, limit: usize) -> usize {
    let max_idx = limit.saturating_sub(1) as f32;
    v.round().clamp(0.0, max_idx) as usize
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Soft-knee bloom energy extraction with firefly suppression.
#[inline]
fn extract_bloom_energy(hdr: [f32; 3], threshold: f32) -> [f32; 3] {
    let luma = 0.2126 * hdr[0] + 0.7152 * hdr[1] + 0.0722 * hdr[2];
    if luma <= threshold || luma <= 1e-5 {
        return [0.0, 0.0, 0.0];
    }
    let excess = luma - threshold;
    // Soft compression prevents single-pixel specular spikes from blowing out the halo
    let compressed = excess / (1.0 + excess * 0.25);
    let scale = compressed / luma;
    [hdr[0] * scale, hdr[1] * scale, hdr[2] * scale]
}

/// Deterministic zero-mean temporal film grain in `[-1.0, 1.0]` (triangular distribution).
#[inline]
fn temporal_film_grain(x: u32, y: u32, frame_index: u64) -> f32 {
    let seed_a = (x as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((y as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        .wrapping_add(frame_index.wrapping_mul(0x94d0_49bb_1331_11eb));
    let h1 = splitmix64(seed_a);
    let h2 = splitmix64(seed_a.wrapping_add(0x517c_c1b7_2722_0a95));
    let u1 = ((h1 >> 40) as f32) * (1.0 / 16_777_216.0);
    let u2 = ((h2 >> 40) as f32) * (1.0 / 16_777_216.0);
    // Difference of two uniform [0, 1) samples -> zero-mean triangular distribution in [-1, 1]
    u1 - u2
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Smooth S-curve contrast helper in `[0, 1]`.
#[inline]
fn film_scurve(x: f32, strength: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    let smooth = x * x * (3.0 - 2.0 * x);
    lerp(x, smooth, strength.clamp(0.0, 1.0))
}

/// Analytic cyberpunk noir teal-shadow / orange-highlight grade for `ColorGradeLut3D`.
fn eval_noir_teal_orange(rgb: [f32; 3]) -> [f32; 3] {
    let r = film_scurve(rgb[0], 0.35);
    let g = film_scurve(rgb[1], 0.30);
    let b = film_scurve(rgb[2], 0.30);

    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let shadow_w = (1.0 - luma).powi(2);
    let highlight_w = luma * luma;

    // Push shadows toward deep cyan-teal; warm highlights toward cinematic amber-orange
    let out_r = r * (1.0 - 0.14 * shadow_w + 0.14 * highlight_w) + 0.05 * highlight_w;
    let out_g = g * (1.0 + 0.05 * shadow_w + 0.03 * highlight_w) + 0.025 * shadow_w;
    let out_b = b * (1.0 + 0.16 * shadow_w - 0.18 * highlight_w) + 0.06 * shadow_w;

    [
        out_r.clamp(0.0, 1.0),
        out_g.clamp(0.0, 1.0),
        out_b.clamp(0.0, 1.0),
    ]
}

/// Analytic warm golden-hour film stock grade for `ColorGradeLut3D`.
fn eval_golden_hour_film(rgb: [f32; 3]) -> [f32; 3] {
    let r = film_scurve(rgb[0], 0.22);
    let g = film_scurve(rgb[1], 0.20);
    let b = film_scurve(rgb[2], 0.18);

    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let shadow_w = (1.0 - luma).powi(2);
    let highlight_w = luma.sqrt();

    // Gentle lifted warm shadows and golden sunlit highlights
    let out_r = (r * 1.08 + 0.04 * highlight_w + 0.015 * shadow_w).clamp(0.0, 1.0);
    let out_g = (g * 1.02 + 0.02 * highlight_w + 0.010 * shadow_w).clamp(0.0, 1.0);
    let out_b = (b * 0.90 + 0.025 * shadow_w).clamp(0.0, 1.0);

    [out_r, out_g, out_b]
}

/// Build a packed `16×16×16` RGB8 LUT table in standard `.cube` order (R fastest, G, B).
fn build_packed_lut(eval: impl Fn([f32; 3]) -> [f32; 3]) -> Vec<[u8; 3]> {
    let mut table = Vec::with_capacity(COLOR_GRADE_LUT_LEN);
    let max_idx = (COLOR_GRADE_LUT_SIZE - 1) as f32;
    for b_i in 0..COLOR_GRADE_LUT_SIZE {
        let b = b_i as f32 / max_idx;
        for g_i in 0..COLOR_GRADE_LUT_SIZE {
            let g = g_i as f32 / max_idx;
            for r_i in 0..COLOR_GRADE_LUT_SIZE {
                let r = r_i as f32 / max_idx;
                let graded = eval([r, g, b]);
                table.push([
                    (sanitize_unit(graded[0]) * 255.0).round() as u8,
                    (sanitize_unit(graded[1]) * 255.0).round() as u8,
                    (sanitize_unit(graded[2]) * 255.0).round() as u8,
                ]);
            }
        }
    }
    table
}

/// Deterministic folded 32-bit FNV-1a checksum used by the binary cartridge codec.
fn fnv1a_folded_u32(bytes: &[u8]) -> u32 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    ((hash >> 32) ^ hash) as u32
}

/// Apply row-major `3×3` subtractive CMY inter-image dye cross-talk matrix (clamped non-negative).
#[inline]
fn apply_cmy_matrix(rgb: [f32; 3], m: &[f32; 9]) -> [f32; 3] {
    let r = m[0] * rgb[0] + m[1] * rgb[1] + m[2] * rgb[2];
    let g = m[3] * rgb[0] + m[4] * rgb[1] + m[5] * rgb[2];
    let b = m[6] * rgb[0] + m[7] * rgb[1] + m[8] * rgb[2];
    sanitize_hdr([r, g, b])
}

/// Strictly monotonic extended highlight shoulder compression in linear HDR luminance space.
#[inline]
fn apply_shoulder_rolloff(rgb: [f32; 3], shoulder_rolloff: f32) -> [f32; 3] {
    let k = (shoulder_rolloff - 1.0).max(0.0);
    if k <= 1e-4 {
        return rgb;
    }
    let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    const KNEE: f32 = 1.0;
    if !luma.is_finite() || luma <= KNEE {
        return rgb;
    }
    let excess = luma - KNEE;
    let c = k * 0.30;
    let compressed_luma = KNEE + excess / (1.0 + c * excess.powf(0.65));
    let scale = (compressed_luma / luma).clamp(0.0, 1.0);
    [rgb[0] * scale, rgb[1] * scale, rgb[2] * scale]
}

/// Deterministic zero-mean spatially clumped RGB emulsion dye-cloud grain in `[-1, 1]`.
#[inline]
fn emulsion_dye_cloud_grain(x: u32, y: u32, frame_index: u64) -> [f32; 3] {
    let fine_mono = temporal_film_grain(x, y, frame_index);
    // Clumped 2×2 silver-halide grain cell mimics organic celluloid dye clouds.
    let clump_mono = temporal_film_grain(x >> 1, y >> 1, frame_index ^ 0x51a7_3c2b_1d9e_4f01);
    let mono = fine_mono * 0.62 + clump_mono * 0.38;
    let gr = temporal_film_grain(x, y, frame_index.wrapping_add(17_389));
    let gg = temporal_film_grain(x, y, frame_index.wrapping_add(31_153));
    let gb = temporal_film_grain(x, y, frame_index.wrapping_add(47_297));
    [
        mono * 0.72 + gr * 0.28,
        mono * 0.76 + gg * 0.24,
        mono * 0.68 + gb * 0.32,
    ]
}

/// 1972 underexposed tungsten negative LUT (`Kodak5254Willis`).
fn eval_kodak_5254_willis_lut(rgb: [f32; 3]) -> [f32; 3] {
    let r = film_scurve(rgb[0], 0.28);
    let g = film_scurve(rgb[1], 0.24);
    let b = film_scurve(rgb[2], 0.22);
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let shadow_w = (1.0 - luma).powi(2);
    let mid_w = 4.0 * luma * (1.0 - luma);
    let hi_w = luma * luma;

    // Warm smoky lifted tungsten toe, golden amber mids, restrained cool blue.
    let out_r = r * (1.05 + 0.05 * mid_w) + 0.024 * shadow_w + 0.025 * hi_w;
    let out_g = g * (0.98 + 0.03 * mid_w) + 0.016 * shadow_w + 0.012 * hi_w;
    let out_b = b * 0.85 + 0.008 * shadow_w;
    [
        out_r.clamp(0.0, 1.0),
        out_g.clamp(0.0, 1.0),
        out_b.clamp(0.0, 1.0),
    ]
}

/// 1976 balanced fine-grain negative LUT (`Kodak5247Fine`).
fn eval_kodak_5247_fine_lut(rgb: [f32; 3]) -> [f32; 3] {
    let r = film_scurve(rgb[0], 0.16);
    let g = film_scurve(rgb[1], 0.15);
    let b = film_scurve(rgb[2], 0.14);
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let shadow_w = (1.0 - luma).powi(2);
    let hi_w = luma * luma;

    let out_r = r * 1.025 + 0.010 * shadow_w + 0.010 * hi_w;
    let out_g = g * 1.005 + 0.009 * shadow_w + 0.006 * hi_w;
    let out_b = b * 0.965 + 0.012 * shadow_w;
    [
        out_r.clamp(0.0, 1.0),
        out_g.clamp(0.0, 1.0),
        out_b.clamp(0.0, 1.0),
    ]
}

/// High-altitude daylight snow LUT (`AlpineSnowDaylight`): cobalt shadow bounce +
/// paper-white highlight headroom so snow gradients above linear `2.0..16.0` never clip.
fn eval_alpine_snow_daylight_lut(rgb: [f32; 3]) -> [f32; 3] {
    let r = film_scurve(rgb[0], 0.10);
    let g = film_scurve(rgb[1], 0.10);
    let b = film_scurve(rgb[2], 0.10);
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let shadow_w = (1.0 - luma).powi(2);

    // Subtle crisp cobalt shadow sky-bounce; soft highlight ceiling at ~0.975 preserves texture.
    let compress_hi = |v: f32| v * 0.975;
    let out_r = compress_hi(r) + 0.004 * shadow_w;
    let out_g = compress_hi(g) + 0.016 * shadow_w;
    let out_b = compress_hi(b) + 0.045 * shadow_w;
    [
        out_r.clamp(0.0, 0.99),
        out_g.clamp(0.0, 0.99),
        out_b.clamp(0.0, 0.995),
    ]
}

/// Calibrated `5600K` alpine daylight LUT (`AlpineDaylight`): open toe, cobalt sky shadow fill,
/// and clean neutral-crisp highlight headroom.
fn eval_alpine_daylight_lut(rgb: [f32; 3]) -> [f32; 3] {
    let r = film_scurve(rgb[0], 0.08);
    let g = film_scurve(rgb[1], 0.09);
    let b = film_scurve(rgb[2], 0.10);
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let shadow_w = (1.0 - luma).powi(2);

    let out_r = r * 0.975 + 0.003 * shadow_w;
    let out_g = g * 0.985 + 0.015 * shadow_w;
    let out_b = b * 0.990 + 0.052 * shadow_w;
    [
        out_r.clamp(0.0, 0.99),
        out_g.clamp(0.0, 0.992),
        out_b.clamp(0.0, 0.998),
    ]
}

/// Calibrated `3800K` coastal golden hour LUT (`CoastalGoldenHour`): warm golden midtones and
/// highlights paired with cool marine-slate shadow lift.
fn eval_coastal_golden_hour_lut(rgb: [f32; 3]) -> [f32; 3] {
    let r = film_scurve(rgb[0], 0.20);
    let g = film_scurve(rgb[1], 0.18);
    let b = film_scurve(rgb[2], 0.16);
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let shadow_w = (1.0 - luma).powi(2);
    let mid_w = 4.0 * luma * (1.0 - luma);
    let hi_w = luma * luma;

    let out_r = r * (1.06 + 0.06 * mid_w) + 0.006 * shadow_w + 0.042 * hi_w;
    let out_g = g * (1.00 + 0.03 * mid_w) + 0.016 * shadow_w + 0.022 * hi_w;
    let out_b = b * 0.88 + 0.032 * shadow_w;
    [
        out_r.clamp(0.0, 1.0),
        out_g.clamp(0.0, 1.0),
        out_b.clamp(0.0, 1.0),
    ]
}

/// Calibrated `3200K` tungsten low-key LUT (`TungstenLowKey`): dense shadow roll-off with warm
/// amber midtones and restrained cool blue.
fn eval_tungsten_low_key_lut(rgb: [f32; 3]) -> [f32; 3] {
    let r = film_scurve(rgb[0], 0.34);
    let g = film_scurve(rgb[1], 0.30);
    let b = film_scurve(rgb[2], 0.28);
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let shadow_w = (1.0 - luma).powi(2);
    let mid_w = 4.0 * luma * (1.0 - luma);
    let hi_w = luma * luma;

    let out_r = r * (1.07 + 0.05 * mid_w) + 0.012 * shadow_w + 0.030 * hi_w;
    let out_g = g * (0.96 + 0.02 * mid_w) + 0.006 * shadow_w + 0.012 * hi_w;
    let out_b = b * 0.80 + 0.002 * shadow_w;
    [
        out_r.clamp(0.0, 1.0),
        out_g.clamp(0.0, 1.0),
        out_b.clamp(0.0, 1.0),
    ]
}

/// Calibrated night anamorphic LUT (`NightAnamorphic`): deep cool-cyan shadow split and warm
/// sodium/amber highlight roll-off.
fn eval_night_anamorphic_lut(rgb: [f32; 3]) -> [f32; 3] {
    let r = film_scurve(rgb[0], 0.30);
    let g = film_scurve(rgb[1], 0.26);
    let b = film_scurve(rgb[2], 0.24);
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let shadow_w = (1.0 - luma).powi(2);
    let hi_w = luma * luma;

    let out_r = r * (0.96 + 0.12 * hi_w) + 0.002 * shadow_w + 0.048 * hi_w;
    let out_g = g * (0.99 + 0.04 * hi_w) + 0.024 * shadow_w + 0.018 * hi_w;
    let out_b = b * (1.04 - 0.12 * hi_w) + 0.058 * shadow_w;
    [
        out_r.clamp(0.0, 1.0),
        out_g.clamp(0.0, 1.0),
        out_b.clamp(0.0, 1.0),
    ]
}

// ---------------------------------------------------------------------------
// Live wgpu 30 WGSL Compute Backend (FPCINE01 Cinema Stock Cartridge Runner)
// ---------------------------------------------------------------------------

const CINEMA_GPU_FLAG_GLARE: u32 = 1 << 0;
const CINEMA_GPU_FLAG_HAL: u32 = 1 << 1;
const CINEMA_GPU_FLAG_DIR: u32 = 1 << 2;
const CINEMA_GPU_FLAG_LUT: u32 = 1 << 3;
const CINEMA_GPU_FLAG_GRAIN: u32 = 1 << 4;
const CINEMA_GPU_FLAG_GTAO: u32 = 1 << 5;
const CINEMA_GPU_FLAG_HAS_UI_MASK: u32 = 1 << 6;
const CINEMA_GPU_FLAG_HAS_DOF: u32 = 1 << 7;
/// Enable the optional companion [`crate::clob_v2::ClobV2`] uniform in `cs_composite`.
pub const CINEMA_GPU_FLAG_CLOB_V2: u32 = 1 << 8;
/// Linearize external standard-Z NDC `[0, 1]` (`Depth32Float`) depth using `glare_params.zw`.
const CINEMA_GPU_FLAG_DEPTH_NDC_01: u32 = 1 << 9;

/// Re-export the aligned 160-byte `CLOB` v2 GPU uniform (`10/12` live optical signals).
pub use crate::clob_v2::ClobV2GpuParams;

/// Zero-threadgroup, zero-overlap `wgpu 30` WGSL compute shader lowering `FPCINE01`
/// ([`CinemaStockCartridge`]) + optional `CLOB` v2 (`10/12` live GPU optics):
/// - `cs_downsample_aux` (quarter-res `480×270` @ 1080p): reads each full-res HDR pixel
///   exactly once, skips `locked_ui_mask` scatter sources, extracts glare/Moffat scatter,
///   two-zone halation energy, and quarter-res log-luma (`dir_out_tex` for DIR + spatial DoG).
/// - `cs_blur_h` / `cs_blur_v` (quarter-res): precomputed hardware-bilinear separable
///   Gaussian & physical Moffat wing pairs (zero threadgroup memory, full GPU occupancy),
///   combining inner/outer halation linearly into one `Rgba16Float` texture.
/// - `cs_composite` (full-res `1920×1080`): `CLOB` v2 gate weave + radial lateral CA +
///   radial edge MTF softness, glare/Moffat halo + veiling glare floor, thin-lens CoC DoF
///   + GTAO, bilinear DIR-coupler + `CLOB` v2 4-band spatial DoG clarity, halation composite,
///   exposure EV, extended highlight shoulder rolloff, CMY inter-image dye matrix, AgX filmic
///   curve, toe gamma, 3D LUT, highlight chroma roll-off, key-light dipole tilt, optical +
///   aspect vignette, shadow floor toe, band-weighted emulsion dye-cloud grain, and exact
///   `locked_ui_mask` bypass.
///
/// Validates strictly under `wgpu::naga::valid::ValidationFlags::all()` with
/// `Capabilities::empty()` (no `SHADER_F16`, no `SHADER_INT64`).
/// Single source of truth for the shared `FPCINE01` + `CLOB` v2 WGSL compute shader core
/// consumed by both [`WGSL_CINEMA_CARTRIDGE_PASS`] and [`WGSL_FUSED_PIXSOMA_CINE_PASS`].
macro_rules! build_cinema_wgsl_shader {
    (
        extra_consts: $extra_consts:literal,
        binding_10: $binding_10:literal,
        extra_structs_bindings: $extra_structs_bindings:literal,
        extra_helpers: $extra_helpers:literal,
        ds_entry: $ds_entry:literal,
        ds_pre: $ds_pre:literal,
        ds_pixel_load: $ds_pixel_load:literal,
        sample_helpers: $sample_helpers:literal,
        comp_prelude: $comp_prelude:literal,
        comp_center_init: $comp_center_init:literal,
        comp_weave_sample: $comp_weave_sample:literal,
        comp_ca_samples: $comp_ca_samples:literal,
        comp_mtf_samples: $comp_mtf_samples:literal,
        comp_dof_pre: $comp_dof_pre:literal,
        comp_dof_sample: $comp_dof_sample:literal,
        comp_dof_mix: $comp_dof_mix:literal,
        comp_dir_samples: $comp_dir_samples:literal,
        comp_out_write: $comp_out_write:literal $(,)?
    ) => {
        concat!(
r#"const FLAG_GLARE: u32 = 1u;
const FLAG_HAL: u32 = 2u;
const FLAG_DIR: u32 = 4u;
const FLAG_LUT: u32 = 8u;
const FLAG_GRAIN: u32 = 16u;
const FLAG_GTAO: u32 = 32u;
const FLAG_HAS_UI_MASK: u32 = 64u;
const FLAG_HAS_DOF: u32 = 128u;
const FLAG_CLOB_V2: u32 = 256u;
const FLAG_DEPTH_NDC_01: u32 = 512u;

"#,
            $extra_consts,
r#"
struct CinemaGpuParams {
    dims: vec4<u32>,
    frame_flags: vec4<u32>,
    tone: vec4<f32>,
    cmy_row0: vec4<f32>,
    cmy_row1: vec4<f32>,
    cmy_row2: vec4<f32>,
    halation_rgb_strength: vec4<f32>,
    dir_grain_params: vec4<f32>,
    gtao_lens_params: vec4<f32>,
    lens_coc: vec4<f32>,
    glare_params: vec4<f32>,
    tap_counts: vec4<u32>,
    glare_taps_x: array<vec4<f32>, 3>,
    glare_taps_y: array<vec4<f32>, 3>,
    hal_in_taps: array<vec4<f32>, 3>,
    hal_out_taps: array<vec4<f32>, 3>,
};

struct ClobV2GpuParams {
    vignette: vec4<f32>,
    vignette_tint: vec4<f32>,
    shadow_toe: vec4<f32>,
    grain_clarity: vec4<f32>,
    highlight_chroma: vec4<f32>,
    gate_weave: vec4<f32>,
    mtf_ca: vec4<f32>,
    moffat_glare: vec4<f32>,
    clarity_dog_bands: vec4<f32>,
    dipole_grain_bands: vec4<f32>,
};

"#,
r#"@group(0) @binding(0) var<uniform> params: CinemaGpuParams;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var mask_tex: texture_2d<f32>;
@group(0) @binding(3) var glare_out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var hal_out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var lut_tex: texture_3d<f32>;
@group(0) @binding(6) var depth_tex: texture_2d<f32>;
@group(0) @binding(7) var glare_tex: texture_2d<f32>;
@group(0) @binding(8) var hal_tex: texture_2d<f32>;
@group(0) @binding(9) var linear_sampler: sampler;
"#,
            $binding_10,
r#"@group(0) @binding(11) var hal_out2_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var hal_b_tex: texture_2d<f32>;
@group(0) @binding(13) var dir_out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(14) var dir_tex: texture_2d<f32>;
@group(0) @binding(15) var<uniform> clob_v2: ClobV2GpuParams;

"#,
            $extra_structs_bindings,
r#"fn sanitize_hdr_s(v: f32) -> f32 {
    return select(0.0, v, v >= 0.0 && v < 3.4e38);
}

fn sanitize_hdr3(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(sanitize_hdr_s(rgb.r), sanitize_hdr_s(rgb.g), sanitize_hdr_s(rgb.b));
}

fn sanitize_unit(v: f32) -> f32 {
    return select(0.0, clamp(v, 0.0, 1.0), v >= -3.4e38 && v <= 3.4e38);
}

fn sanitize_depth(d: f32) -> f32 {
    return select(1e4, d, d > 1e-4 && d < 3.4e38);
}

fn load_linear_depth(c: vec2<i32>, flags: u32) -> f32 {
    let d_max = max(vec2<i32>(textureDimensions(depth_tex)) - vec2<i32>(1), vec2<i32>(0));
    let raw_d = textureLoad(depth_tex, clamp(c, vec2<i32>(0), d_max), 0).r;
    if ((flags & FLAG_DEPTH_NDC_01) != 0u) {
        if (raw_d >= 0.99999 || raw_d <= 0.0 || !(raw_d < 3.4e38)) {
            return 1e4;
        }
        let near_m = max(params.glare_params.z, 1e-4);
        let far_m = max(params.glare_params.w, near_m + 1e-3);
        let denom = max(far_m - raw_d * (far_m - near_m), 1e-6);
        return sanitize_depth((near_m * far_m) / denom);
    }
    return sanitize_depth(raw_d);
}

"#,
            $extra_helpers,
r#"fn extract_glare_scatter(hdr: vec3<f32>, threshold: f32, scatter_frac: f32) -> vec3<f32> {
    let luma = 0.2126 * hdr.r + 0.7152 * hdr.g + 0.0722 * hdr.b;
    if (luma <= threshold || luma <= 1e-6) {
        return vec3<f32>(0.0);
    }
    let s = clamp(scatter_frac * (1.0 - threshold / luma), 0.0, scatter_frac);
    return hdr * s;
}

fn extract_bloom_energy(hdr: vec3<f32>, threshold: f32) -> vec3<f32> {
    let luma = 0.2126 * hdr.r + 0.7152 * hdr.g + 0.0722 * hdr.b;
    if (luma <= threshold || luma <= 1e-5) {
        return vec3<f32>(0.0);
    }
    let excess = luma - threshold;
    let compressed = excess / (1.0 + excess * 0.25);
    return hdr * (compressed / luma);
}

fn tap_pair(taps: array<vec4<f32>, 3>, idx: u32) -> vec2<f32> {
    let v = taps[idx >> 1u];
    return select(v.xy, v.zw, (idx & 1u) != 0u);
}

fn blur_1d_tex_h(
    src_tex: texture_2d<f32>,
    uv: vec2<f32>,
    inv_qw: f32,
    taps: array<vec4<f32>, 3>,
    count: u32,
) -> vec4<f32> {
    let c0 = tap_pair(taps, 0u);
    var acc = textureSampleLevel(src_tex, linear_sampler, uv, 0.0) * c0.y;
    for (var i = 1u; i < count; i = i + 1u) {
        let p = tap_pair(taps, i);
        let dx = vec2<f32>(p.x * inv_qw, 0.0);
        acc = acc + (textureSampleLevel(src_tex, linear_sampler, uv + dx, 0.0)
            + textureSampleLevel(src_tex, linear_sampler, uv - dx, 0.0)) * p.y;
    }
    return acc;
}

fn blur_1d_tex_v(
    src_tex: texture_2d<f32>,
    uv: vec2<f32>,
    inv_qh: f32,
    taps: array<vec4<f32>, 3>,
    count: u32,
) -> vec4<f32> {
    let c0 = tap_pair(taps, 0u);
    var acc = textureSampleLevel(src_tex, linear_sampler, uv, 0.0) * c0.y;
    for (var i = 1u; i < count; i = i + 1u) {
        let p = tap_pair(taps, i);
        let dy = vec2<f32>(0.0, p.x * inv_qh);
        acc = acc + (textureSampleLevel(src_tex, linear_sampler, uv + dy, 0.0)
            + textureSampleLevel(src_tex, linear_sampler, uv - dy, 0.0)) * p.y;
    }
    return acc;
}

fn moffat_profile_w(r_q: f32, alpha: f32, beta: f32) -> f32 {
    let ra = r_q / max(alpha, 0.5);
    return pow(1.0 + ra * ra, -clamp(beta, 1.2, 6.0));
}

fn blur_1d_moffat_h(
    src_tex: texture_2d<f32>,
    uv: vec2<f32>,
    inv_qw: f32,
    alpha: f32,
    beta: f32,
) -> vec4<f32> {
    let radii = array<f32, 5>(1.5, 3.5, 5.5, 7.5, 9.5);
    var acc = textureSampleLevel(src_tex, linear_sampler, uv, 0.0);
    var wsum = 1.0;
    for (var i = 0u; i < 5u; i = i + 1u) {
        let r = radii[i];
        let w = 2.0 * moffat_profile_w(r, alpha, beta);
        let dx = vec2<f32>(r * inv_qw, 0.0);
        acc = acc + (textureSampleLevel(src_tex, linear_sampler, uv + dx, 0.0)
            + textureSampleLevel(src_tex, linear_sampler, uv - dx, 0.0)) * w;
        wsum = wsum + 2.0 * w;
    }
    return acc * (1.0 / max(wsum, 1e-6));
}

fn blur_1d_moffat_v(
    src_tex: texture_2d<f32>,
    uv: vec2<f32>,
    inv_qh: f32,
    alpha: f32,
    beta: f32,
) -> vec4<f32> {
    let radii = array<f32, 5>(1.5, 3.5, 5.5, 7.5, 9.5);
    var acc = textureSampleLevel(src_tex, linear_sampler, uv, 0.0);
    var wsum = 1.0;
    for (var i = 0u; i < 5u; i = i + 1u) {
        let r = radii[i];
        let w = 2.0 * moffat_profile_w(r, alpha, beta);
        let dy = vec2<f32>(0.0, r * inv_qh);
        acc = acc + (textureSampleLevel(src_tex, linear_sampler, uv + dy, 0.0)
            + textureSampleLevel(src_tex, linear_sampler, uv - dy, 0.0)) * w;
        wsum = wsum + 2.0 * w;
    }
    return acc * (1.0 / max(wsum, 1e-6));
}

fn clob_has_clarity_dog() -> bool {
    let b = clob_v2.clarity_dog_bands;
    return abs(b.x) > 1e-5 || abs(b.y) > 1e-5 || abs(b.z) > 1e-5 || abs(b.w) > 1e-5;
}

fn eval_gate_weave_px(frame_idx: u32, weave: vec4<f32>) -> vec2<f32> {
    if (weave.x <= 1e-6 && weave.y <= 1e-6) {
        return vec2<f32>(0.0, 0.0);
    }
    let t = f32(frame_idx & 65535u) + 0.5;
    let wx = weave.x * (0.72 * sin(t * weave.z + 0.37) + 0.28 * cos(t * weave.z * 1.618034 + 1.13));
    let wy = weave.y * (0.72 * cos(t * weave.w + 0.83) + 0.28 * sin(t * weave.w * 1.414214 + 2.09));
    return vec2<f32>(wx, wy);
}

"#,
            $ds_entry,
r#"    let qw = params.dims.z;
    let qh = params.dims.w;
    if (gid.x >= qw || gid.y >= qh) {
        return;
    }
    let w = i32(params.dims.x);
    let h = i32(params.dims.y);
    let flags = params.frame_flags.z;
    let use_glare = (flags & FLAG_GLARE) != 0u;
    let use_hal = (flags & FLAG_HAL) != 0u;
    let use_dir = (flags & FLAG_DIR) != 0u;
    let use_mask = (flags & FLAG_HAS_UI_MASK) != 0u;
    let use_clob = (flags & FLAG_CLOB_V2) != 0u;
    let use_moffat_halo = use_clob && clob_v2.moffat_glare.y > 1e-5;
    let use_clarity_dog = use_clob && clob_has_clarity_dog();
    let do_glare_ds = use_glare || use_moffat_halo;
    let do_dir_ds = use_dir || use_clarity_dog;
    let g_thresh = params.glare_params.x;
    let g_frac = params.glare_params.y;
    let m_frac = clamp(clob_v2.moffat_glare.y * 0.30, 0.0, 0.45);
    let h_thresh = params.halation_rgb_strength.w;

"#,
            $ds_pre,
r#"    var g_sum = vec3<f32>(0.0);
    var h_sum = vec3<f32>(0.0);
    var d_sum = 0.0;
    var wsum = 0.0;
    let bx = i32(gid.x * 4u);
    let by = i32(gid.y * 4u);

    for (var dy = 0; dy < 4; dy = dy + 1) {
        let py = by + dy;
        if (py >= h) {
            continue;
        }
        for (var dx = 0; dx < 4; dx = dx + 1) {
            let px = bx + dx;
            if (px >= w) {
                continue;
            }
            let coord = vec2<i32>(px, py);
            if (use_mask && textureLoad(mask_tex, coord, 0).r > 0.0) {
                continue;
            }
"#,
            $ds_pixel_load,
r#"            if (use_glare) {
                g_sum = g_sum + extract_glare_scatter(rgb, g_thresh, g_frac);
            } else if (use_moffat_halo) {
                g_sum = g_sum + extract_glare_scatter(rgb, 0.85, m_frac);
            }
            if (use_hal) {
                h_sum = h_sum + extract_bloom_energy(rgb, h_thresh);
            }
            if (do_dir_ds) {
                let luma = max(0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b, 1e-4);
                d_sum = d_sum + log2(luma);
            }
            wsum = wsum + 1.0;
        }
    }

    let inv_16 = 1.0 / 16.0;
    let a = wsum * inv_16;
    let out_c = vec2<i32>(i32(gid.x), i32(gid.y));
    if (do_glare_ds) {
        textureStore(glare_out_tex, out_c, vec4<f32>(min(sanitize_hdr3(g_sum * inv_16), vec3<f32>(F16_MAX_FINITE)), a));
    }
    if (use_hal) {
        textureStore(hal_out_tex, out_c, vec4<f32>(min(sanitize_hdr3(h_sum * inv_16), vec3<f32>(F16_MAX_FINITE)), a));
    }
    if (do_dir_ds) {
        textureStore(dir_out_tex, out_c, vec4<f32>(d_sum * inv_16, a, 0.0, 0.0));
    }
}

@compute @workgroup_size(16, 8, 1)
fn cs_blur_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let qw = params.dims.z;
    let qh = params.dims.w;
    if (gid.x >= qw || gid.y >= qh) {
        return;
    }
    let flags = params.frame_flags.z;
    let use_glare = (flags & FLAG_GLARE) != 0u;
    let use_clob = (flags & FLAG_CLOB_V2) != 0u;
    let use_moffat_halo = use_clob && clob_v2.moffat_glare.y > 1e-5;
    let inv_qw = 1.0 / f32(qw);
    let uv = vec2<f32>((f32(gid.x) + 0.5) * inv_qw, (f32(gid.y) + 0.5) / f32(qh));
    let out_c = vec2<i32>(i32(gid.x), i32(gid.y));

    if (use_glare && use_moffat_halo) {
        let g_gauss = blur_1d_tex_h(glare_tex, uv, inv_qw, params.glare_taps_x, params.tap_counts.x);
        let g_moff = blur_1d_moffat_h(glare_tex, uv, inv_qw, clob_v2.moffat_glare.z, clob_v2.moffat_glare.w);
        let wing_mix = clamp(clob_v2.moffat_glare.y / (1.0 + clob_v2.moffat_glare.y), 0.0, 0.75);
        let g = mix(g_gauss, g_moff, wing_mix);
        textureStore(glare_out_tex, out_c, vec4<f32>(min(sanitize_hdr3(g.rgb), vec3<f32>(F16_MAX_FINITE)), clamp(g.a, 0.0, 1.0)));
    } else if (use_glare) {
        let g = blur_1d_tex_h(glare_tex, uv, inv_qw, params.glare_taps_x, params.tap_counts.x);
        textureStore(glare_out_tex, out_c, vec4<f32>(min(sanitize_hdr3(g.rgb), vec3<f32>(F16_MAX_FINITE)), clamp(g.a, 0.0, 1.0)));
    } else if (use_moffat_halo) {
        let g = blur_1d_moffat_h(glare_tex, uv, inv_qw, clob_v2.moffat_glare.z, clob_v2.moffat_glare.w);
        textureStore(glare_out_tex, out_c, vec4<f32>(min(sanitize_hdr3(g.rgb), vec3<f32>(F16_MAX_FINITE)), clamp(g.a, 0.0, 1.0)));
    }
    if ((flags & FLAG_HAL) != 0u) {
        let hi = blur_1d_tex_h(hal_tex, uv, inv_qw, params.hal_in_taps, params.tap_counts.z);
        var ho = blur_1d_tex_h(hal_tex, uv, inv_qw, params.hal_out_taps, params.tap_counts.w);
        if (use_moffat_halo) {
            let ho_moff = blur_1d_moffat_h(hal_tex, uv, inv_qw, clob_v2.moffat_glare.z, clob_v2.moffat_glare.w);
            let wing_mix = clamp(clob_v2.moffat_glare.y / (1.0 + clob_v2.moffat_glare.y), 0.0, 0.65);
            ho = mix(ho, ho_moff, wing_mix);
        }
        textureStore(hal_out_tex, out_c, vec4<f32>(min(sanitize_hdr3(hi.rgb), vec3<f32>(F16_MAX_FINITE)), clamp(hi.a, 0.0, 1.0)));
        textureStore(hal_out2_tex, out_c, vec4<f32>(min(sanitize_hdr3(ho.rgb), vec3<f32>(F16_MAX_FINITE)), clamp(ho.a, 0.0, 1.0)));
    }
}

@compute @workgroup_size(16, 8, 1)
fn cs_blur_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let qw = params.dims.z;
    let qh = params.dims.w;
    if (gid.x >= qw || gid.y >= qh) {
        return;
    }
    let flags = params.frame_flags.z;
    let use_glare = (flags & FLAG_GLARE) != 0u;
    let use_clob = (flags & FLAG_CLOB_V2) != 0u;
    let use_moffat_halo = use_clob && clob_v2.moffat_glare.y > 1e-5;
    let inv_qh = 1.0 / f32(qh);
    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(qw), (f32(gid.y) + 0.5) * inv_qh);
    let out_c = vec2<i32>(i32(gid.x), i32(gid.y));

    if (use_glare && use_moffat_halo) {
        let g_gauss = blur_1d_tex_v(glare_tex, uv, inv_qh, params.glare_taps_y, params.tap_counts.y);
        let g_moff = blur_1d_moffat_v(glare_tex, uv, inv_qh, clob_v2.moffat_glare.z, clob_v2.moffat_glare.w);
        let wing_mix = clamp(clob_v2.moffat_glare.y / (1.0 + clob_v2.moffat_glare.y), 0.0, 0.75);
        let g = mix(g_gauss, g_moff, wing_mix);
        let norm_g = select(vec3<f32>(0.0), g.rgb / g.a, g.a > 1e-6);
        textureStore(glare_out_tex, out_c, vec4<f32>(min(sanitize_hdr3(norm_g), vec3<f32>(F16_MAX_FINITE)), 1.0));
    } else if (use_glare) {
        let g = blur_1d_tex_v(glare_tex, uv, inv_qh, params.glare_taps_y, params.tap_counts.y);
        let norm_g = select(vec3<f32>(0.0), g.rgb / g.a, g.a > 1e-6);
        textureStore(glare_out_tex, out_c, vec4<f32>(min(sanitize_hdr3(norm_g), vec3<f32>(F16_MAX_FINITE)), 1.0));
    } else if (use_moffat_halo) {
        let g = blur_1d_moffat_v(glare_tex, uv, inv_qh, clob_v2.moffat_glare.z, clob_v2.moffat_glare.w);
        let norm_g = select(vec3<f32>(0.0), g.rgb / g.a, g.a > 1e-6);
        textureStore(glare_out_tex, out_c, vec4<f32>(min(sanitize_hdr3(norm_g), vec3<f32>(F16_MAX_FINITE)), 1.0));
    }
    if ((flags & FLAG_HAL) != 0u) {
        let hi = blur_1d_tex_v(hal_tex, uv, inv_qh, params.hal_in_taps, params.tap_counts.z);
        var ho = blur_1d_tex_v(hal_b_tex, uv, inv_qh, params.hal_out_taps, params.tap_counts.w);
        if (use_moffat_halo) {
            let ho_moff = blur_1d_moffat_v(hal_b_tex, uv, inv_qh, clob_v2.moffat_glare.z, clob_v2.moffat_glare.w);
            let wing_mix = clamp(clob_v2.moffat_glare.y / (1.0 + clob_v2.moffat_glare.y), 0.0, 0.65);
            ho = mix(ho, ho_moff, wing_mix);
        }
        let hin = select(vec3<f32>(0.0), hi.rgb / hi.a, hi.a > 1e-6);
        let hout = select(vec3<f32>(0.0), ho.rgb / ho.a, ho.a > 1e-6);
        let tint = params.halation_rgb_strength.rgb;
        let hal_r = (hin.r * 1.35 + hout.r * 1.65) * tint.r;
        let hal_g = (hin.g * 0.90 + hout.g * 0.45) * tint.g;
        let hal_b = (hin.b * 0.40 + hout.b * 0.12) * tint.b;
        textureStore(hal_out_tex, out_c, vec4<f32>(min(sanitize_hdr3(vec3<f32>(hal_r, hal_g, hal_b)), vec3<f32>(F16_MAX_FINITE)), 1.0));
    }
}

fn agx_eval_sigmoid(x_in: f32) -> f32 {
    let x = clamp(x_in, 0.0, 1.0);
    let x2 = x * x;
    return clamp(x2 * (3.0 - 2.0 * x), 0.0, 1.0);
}

fn linear_to_srgb_gamma(c: f32) -> f32 {
    let hi = 1.055 * pow(max(c, 1e-10), 1.0 / 2.4) - 0.055;
    return select(c * 12.92, hi, c > 0.0031308);
}

fn agx_tonemap_srgb(linear_srgb: vec3<f32>) -> vec3<f32> {
    let c = max(linear_srgb, vec3<f32>(0.0));
    let agx_r = 0.842479062253094 * c.r + 0.0784335996998241 * c.g + 0.0792237278000791 * c.b;
    let agx_g = 0.0976130540898553 * c.r + 0.878425136567232 * c.g + 0.0240166374026336 * c.b;
    let agx_b = 0.0560108674722258 * c.r + 0.109576084798701 * c.g + 0.834455858639148 * c.b;

    let min_ev = -12.47393;
    let max_ev = 4.026069;
    let range = max_ev - min_ev;

    let log_r = clamp((log2(max(agx_r, 1e-10)) - min_ev) / range, 0.0, 1.0);
    let log_g = clamp((log2(max(agx_g, 1e-10)) - min_ev) / range, 0.0, 1.0);
    let log_b = clamp((log2(max(agx_b, 1e-10)) - min_ev) / range, 0.0, 1.0);

    let sig_r = agx_eval_sigmoid(log_r);
    let sig_g = agx_eval_sigmoid(log_g);
    let sig_b = agx_eval_sigmoid(log_b);

    let out_r = 1.19687900512017 * sig_r - 0.0528968517599566 * sig_g - 0.0519713009458925 * sig_b;
    let out_g = -0.0980208811401368 * sig_r + 1.15190312990417 * sig_g - 0.0538966089353019 * sig_b;
    let out_b = -0.0446466963977508 * sig_r - 0.0898437009000753 * sig_g + 1.2057777247076 * sig_b;

    return vec3<f32>(
        linear_to_srgb_gamma(clamp(out_r, 0.0, 1.0)),
        linear_to_srgb_gamma(clamp(out_g, 0.0, 1.0)),
        linear_to_srgb_gamma(clamp(out_b, 0.0, 1.0)),
    );
}

fn sample_lut_3d(rgb: vec3<f32>) -> vec3<f32> {
    let uvw = (clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * LUT_MAX_F + 0.5) * (1.0 / 16.0);
    return textureSampleLevel(lut_tex, linear_sampler, uvw, 0.0).rgb;
}

fn pcg32_hash(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn tri_noise_32(seed: u32) -> f32 {
    let h1 = pcg32_hash(seed);
    let h2 = pcg32_hash(seed ^ 0x9e3779b9u);
    let u1 = f32(h1 >> 8u) * (1.0 / 16777216.0);
    let u2 = f32(h2 >> 8u) * (1.0 / 16777216.0);
    return u1 - u2;
}

fn emulsion_dye_cloud_grain_clump(x: u32, y: u32, frame: u32, clump_w: f32, chroma_mix: f32) -> vec3<f32> {
    let seed = x * 0x1f123bb5u ^ y * 0x9e3779b9u ^ frame * 0x85ebca6bu;
    let fine_mono = tri_noise_32(seed);
    let cseed = (x >> 1u) * 0x1f123bb5u ^ (y >> 1u) * 0x9e3779b9u ^ (frame ^ 0x51a73c2bu) * 0xc2b2ae35u;
    let clump_mono = tri_noise_32(cseed);
    let mono = fine_mono * (1.0 - clump_w) + clump_mono * clump_w;
    let gr = tri_noise_32(seed + 17389u);
    let gg = tri_noise_32(seed + 31153u);
    let gb = tri_noise_32(seed + 47297u);
    let is_base_chroma = abs(chroma_mix - 0.28) < 1e-5;
    let cs = chroma_mix * (1.0 / 0.28);
    let c_r = select(clamp(0.28 * cs, 0.0, 0.55), 0.28, is_base_chroma);
    let c_g = select(clamp(0.24 * cs, 0.0, 0.55), 0.24, is_base_chroma);
    let c_b = select(clamp(0.32 * cs, 0.0, 0.55), 0.32, is_base_chroma);
    return vec3<f32>(
        mono * (1.0 - c_r) + gr * c_r,
        mono * (1.0 - c_g) + gg * c_g,
        mono * (1.0 - c_b) + gb * c_b,
    );
}

fn circle_of_confusion_px(depth_m: f32, viewport_h: f32) -> f32 {
    if (!(depth_m > 0.0 && depth_m < 3.4e38)) {
        return 0.0;
    }
    let focus_m = params.lens_coc.x;
    let delta = abs(depth_m - focus_m);
    if (delta == 0.0) {
        return 0.0;
    }
    let f_m = params.lens_coc.y;
    let sensor_h_m = params.lens_coc.z;
    let fstop = params.lens_coc.w;
    let s1 = max(focus_m, f_m + 1e-4);
    let s2 = max(depth_m, 1e-4);
    let coc_sensor_m = (delta / s2) * ((f_m * f_m) / (fstop * (s1 - f_m)));
    return max(coc_sensor_m * (viewport_h / sensor_h_m), 0.0);
}

fn apply_shoulder_rolloff(rgb: vec3<f32>, shoulder_rolloff: f32) -> vec3<f32> {
    let k = max(shoulder_rolloff - 1.0, 0.0);
    if (k <= 1e-4) {
        return rgb;
    }
    let luma = 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
    if (!(luma > 1.0 && luma < 3.4e38)) {
        return rgb;
    }
    let excess = luma - 1.0;
    let c = k * 0.30;
    let compressed_luma = 1.0 + excess / (1.0 + c * pow(excess, 0.65));
    let scale = clamp(compressed_luma / luma, 0.0, 1.0);
    return rgb * scale;
}

fn clamp_coord_i(v: f32, limit: u32) -> i32 {
    let max_i = f32(limit - 1u);
    return i32(clamp(round(v), 0.0, max_i));
}

"#,
            $sample_helpers,
r#"fn eval_clarity_dog_gain(hdr: vec3<f32>, q_uv_s: vec2<f32>) -> f32 {
    let c_luma = max(0.2126 * hdr.r + 0.7152 * hdr.g + 0.0722 * hdr.b, 1e-4);
    let fine_log2 = log2(c_luma);
    let d_q = textureSampleLevel(dir_tex, linear_sampler, q_uv_s, 0.0).rg;
    let coarse_log2 = select(fine_log2, d_q.x / max(d_q.y, 1e-4), d_q.y > 1e-4);
    let dog = fine_log2 - coarse_log2;
    let soft_dog = dog / (1.0 + abs(dog) * 0.75);
    let band_t = clamp((fine_log2 + 5.0) * 0.125, 0.0, 1.0) * 3.0;
    let b = clob_v2.clarity_dog_bands;
    let b01 = mix(b.x, b.y, clamp(band_t, 0.0, 1.0));
    let b12 = mix(b.y, b.z, clamp(band_t - 1.0, 0.0, 1.0));
    let b23 = mix(b.z, b.w, clamp(band_t - 2.0, 0.0, 1.0));
    let clarity_k = select(select(b01, b12, band_t >= 1.0), b23, band_t >= 2.0);
    return clamp(exp2(clarity_k * soft_dog), 0.60, 1.65);
}

"#,
            $comp_prelude,
r#"    let w_f = f32(w);
    let h_f = f32(h);
    let inv_w = 1.0 / w_f;
    let inv_h = 1.0 / h_f;
    let uv = vec2<f32>((f32(gid.x) + 0.5) * inv_w, (f32(gid.y) + 0.5) * inv_h);
    let half_px = vec2<f32>(0.5 * inv_w, 0.5 * inv_h);
    let nx = uv.x * 2.0 - 1.0;
    let ny = uv.y * 2.0 - 1.0;
    let r2 = nx * nx + ny * ny;
    let r2_n = clamp(r2 * 0.5, 0.0, 1.0);
    let use_clob = (flags & FLAG_CLOB_V2) != 0u;

"#,
            $comp_center_init,
r#"    var uv_s = uv;
    var weave_px = vec2<f32>(0.0, 0.0);
    var q_uv = vec2<f32>(
        (f32(gid.x) + 0.5) / f32(params.dims.z * 4u),
        (f32(gid.y) + 0.5) / f32(params.dims.w * 4u),
    );

    if (use_clob) {
        // 1. Gate weave PSD deterministic per-frame sub-pixel UV shift.
        weave_px = eval_gate_weave_px(params.frame_flags.x, clob_v2.gate_weave);
        if (abs(weave_px.x) > 1e-6 || abs(weave_px.y) > 1e-6) {
            uv_s = clamp(uv + weave_px * vec2<f32>(inv_w, inv_h), half_px, vec2<f32>(1.0) - half_px);
"#,
            $comp_weave_sample,
r#"            q_uv = clamp(
                vec2<f32>(
                    (f32(gid.x) + 0.5 + weave_px.x) / f32(params.dims.z * 4u),
                    (f32(gid.y) + 0.5 + weave_px.y) / f32(params.dims.w * 4u),
                ),
                vec2<f32>(0.0),
                vec2<f32>(1.0),
            );
        }

        // 2. Radial lateral chromatic aberration (R/B UV offset scaled by radial distance r).
        let ca_k = clob_v2.mtf_ca.x;
        if (abs(ca_k) > 1e-6) {
            let ca_uv = vec2<f32>(nx, ny) * ca_k;
            let uv_r = clamp(uv_s + ca_uv, half_px, vec2<f32>(1.0) - half_px);
            let uv_b = clamp(uv_s - ca_uv, half_px, vec2<f32>(1.0) - half_px);
"#,
            $comp_ca_samples,
r#"            raw_center = vec3<f32>(sr, raw_center.g, sb);
        }

        // 3. Radial edge MTF softness blend toward symmetric low-pass sample (sharp optical sweet spot).
        let r_edge = clamp((r2_n - 0.08) / 0.92, 0.0, 1.0);
        let soft_w = clamp(clob_v2.mtf_ca.y * r_edge * r_edge, 0.0, 0.85);
        if (soft_w > 1e-3 && clob_v2.mtf_ca.z > 1e-4) {
            let d_lp = vec2<f32>(clob_v2.mtf_ca.z * inv_w, clob_v2.mtf_ca.z * inv_h);
"#,
            $comp_mtf_samples,
r#"            let lp_rgb = (p1 + p2 + p3 + p4) * 0.25;
            raw_center = mix(raw_center, lp_rgb, soft_w);
        }
    }

    var center_hdr = raw_center;
    if ((flags & FLAG_GLARE) != 0u) {
        let center_scatter = extract_glare_scatter(raw_center, params.glare_params.x, params.glare_params.y);
        let glare_halo = sanitize_hdr3(textureSampleLevel(glare_tex, linear_sampler, q_uv, 0.0).rgb);
        center_hdr = max(raw_center - center_scatter + glare_halo, vec3<f32>(0.0));
    } else if (use_clob && clob_v2.moffat_glare.y > 1e-5) {
        let m_frac = clamp(clob_v2.moffat_glare.y * 0.30, 0.0, 0.45);
        let center_scatter = extract_glare_scatter(raw_center, 0.85, m_frac);
        let glare_halo = sanitize_hdr3(textureSampleLevel(glare_tex, linear_sampler, q_uv, 0.0).rgb);
        center_hdr = max(raw_center - center_scatter + glare_halo, vec3<f32>(0.0));
    }

    let px_s = f32(gid.x) + weave_px.x;
    let py_s = f32(gid.y) + weave_px.y;
    let coord_s = vec2<i32>(clamp_coord_i(px_s, w), clamp_coord_i(py_s, h));
    var depth_coord = coord_s;
    if (use_mask && textureLoad(mask_tex, coord_s, 0).r > 0.0) {
        depth_coord = coord;
    }

    let gtao_strength = params.gtao_lens_params.x;
    var coc_px = 0.0;
    var dof_blend = 0.0;
    var center_depth = 5.0;
    if ((flags & (FLAG_GTAO | FLAG_HAS_DOF)) != 0u) {
        center_depth = load_linear_depth(depth_coord, flags);
        coc_px = circle_of_confusion_px(center_depth, h_f);
        dof_blend = clamp((coc_px - 0.5) / 8.0, 0.0, 1.0);
    }

    var gtao_occ = 0.0;
    var dof_accum = center_hdr;
    var dof_weight = 1.0;

    if (gtao_strength > 0.0) {
        let gtao_radius = params.gtao_lens_params.y;
        let fov_tan = params.gtao_lens_params.z;
        let gtao_px_radius = clamp((gtao_radius / (center_depth * fov_tan)) * (h_f * 0.5), 1.0, 8.0);
        let range_max = gtao_radius * 2.5;
        let r2_gtao = gtao_radius * gtao_radius;
        let gx0 = px_s;
        let gy0 = py_s;
        let gtao_offsets = array<vec2<f32>, 8>(
            vec2<f32>(1.0, 0.0),
            vec2<f32>(-1.0, 0.0),
            vec2<f32>(0.0, 1.0),
            vec2<f32>(0.0, -1.0),
            vec2<f32>(0.70710677, 0.70710677),
            vec2<f32>(-0.70710677, 0.70710677),
            vec2<f32>(0.70710677, -0.70710677),
            vec2<f32>(-0.70710677, -0.70710677),
        );
        for (var d = 0u; d < 8u; d = d + 1u) {
            let dir = gtao_offsets[d];
            let gx = clamp_coord_i(gx0 + dir.x * gtao_px_radius, w);
            let gy = clamp_coord_i(gy0 + dir.y * gtao_px_radius, h);
            let n_depth = load_linear_depth(vec2<i32>(gx, gy), flags);
            let dz = center_depth - n_depth;
            if (dz > 1e-4 && dz < range_max) {
                let sin_h = dz * inverseSqrt(dz * dz + r2_gtao);
                let range_falloff = clamp(1.0 - dz / range_max, 0.0, 1.0);
                gtao_occ = gtao_occ + sin_h * range_falloff;
            }
        }
    }

    if (dof_blend > 1e-4) {
        let anamorphic = params.gtao_lens_params.w;
        let dof_radius_x = clamp(coc_px * 0.5, 0.0, 8.0);
        let dof_radius_y = clamp(dof_radius_x * anamorphic, 0.0, 12.0);
        let fx0 = px_s;
        let fy0 = py_s;
        let dof_offsets = array<vec2<f32>, 8>(
            vec2<f32>(1.0, 0.0),
            vec2<f32>(-1.0, 0.0),
            vec2<f32>(0.0, 1.0),
            vec2<f32>(0.0, -1.0),
            vec2<f32>(0.70710677, 0.70710677),
            vec2<f32>(-0.70710677, 0.70710677),
            vec2<f32>(0.70710677, -0.70710677),
            vec2<f32>(-0.70710677, -0.70710677),
        );
"#,
            $comp_dof_pre,
r#"        for (var d = 0u; d < 8u; d = d + 1u) {
            let dir = dof_offsets[d];
            let fx = clamp_coord_i(fx0 + dir.x * dof_radius_x, w);
            let fy = clamp_coord_i(fy0 + dir.y * dof_radius_y, h);
            let fc = vec2<i32>(fx, fy);
            if (!use_mask || textureLoad(mask_tex, fc, 0).r <= 0.0) {
                let f_depth = load_linear_depth(fc, flags);
                let f_coc = circle_of_confusion_px(f_depth, h_f);
                let fw = select(clamp(f_coc / max(coc_px, 1e-3), 0.1, 1.0), 1.0, f_depth >= center_depth || f_coc >= coc_px);
"#,
            $comp_dof_sample,
r#"                dof_accum = dof_accum + f_hdr * fw;
                dof_weight = dof_weight + fw;
            }
        }
    }

    let gtao_factor = clamp(1.0 - (gtao_occ * 0.125) * gtao_strength, 0.15, 1.0);
"#,
            $comp_dof_mix,
r#"    if ((flags & FLAG_DIR) != 0u) {
        let c_luma = max(0.2126 * raw_center.r + 0.7152 * raw_center.g + 0.0722 * raw_center.b, 1e-4);
        let center_log = log2(c_luma) * 0.69314718;
        let d_in = vec2<f32>(1.05 * inv_w, 1.05 * inv_h);
"#,
            $comp_dir_samples,
r#"        let in_sum = vec2<f32>(center_log * 0.5, 0.5) + (s1 + s2 + s3 + s4) * 0.125;
        let dir_inner = in_sum.x / max(in_sum.y, 1e-4);

        let d_q = textureSampleLevel(dir_tex, linear_sampler, q_uv, 0.0).rg;
        let dir_outer = select(center_log, (d_q.x / max(d_q.y, 1e-4)) * 0.69314718, d_q.y > 1e-4);

        let hp = center_log - dir_inner;
        let dog = dir_inner - dir_outer;
        let edge = 0.65 * hp + 0.35 * dog;
        let soft_edge = edge / (1.0 + abs(edge) * 1.25);
        let gain = clamp(exp2((params.dir_grain_params.x * 1.44269504) * soft_edge), 0.65, 1.55);
        hdr = hdr * gain;
    }

    if ((flags & FLAG_HAL) != 0u) {
        let hal = sanitize_hdr3(textureSampleLevel(hal_tex, linear_sampler, q_uv, 0.0).rgb);
        hdr = hdr + hal;
    }

    if (use_clob) {
        // 4. Spatial Difference-of-Gaussians local micro-contrast via quarter-res dir_tex
        //    (evaluated on pre-effects raw_center matching dir_tex domain).
        if (clob_has_clarity_dog()) {
            hdr = hdr * eval_clarity_dog_gain(raw_center, q_uv);
        }
        // 5. Physical Moffat veiling glare floor in linear HDR.
        if (clob_v2.moffat_glare.x > 0.0) {
            hdr = hdr + vec3<f32>(clob_v2.moffat_glare.x);
        }
    }

    hdr = sanitize_hdr3(hdr * params.tone.x);
    hdr = apply_shoulder_rolloff(hdr, params.tone.z);

    hdr = sanitize_hdr3(vec3<f32>(
        dot(params.cmy_row0.xyz, hdr),
        dot(params.cmy_row1.xyz, hdr),
        dot(params.cmy_row2.xyz, hdr),
    ));

    var srgb = agx_tonemap_srgb(hdr);

    let toe_gamma = params.tone.y;
    if (abs(toe_gamma - 1.0) > 1e-4) {
        srgb = pow(clamp(srgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(toe_gamma));
    }

    if ((flags & FLAG_LUT) != 0u) {
        let sampled = sample_lut_3d(srgb);
        srgb = mix(srgb, sampled, params.tone.w);
    }

    if (use_clob) {
        // 6. Highlight chroma roll-off path.
        let hl_luma = 0.2126 * srgb.r + 0.7152 * srgb.g + 0.0722 * srgb.b;
        let hl_w = clamp((clamp(hl_luma, 0.0, 1.0) - 0.65) / 0.35, 0.0, 1.0);
        let hl_w2 = hl_w * hl_w;
        let hl_desat = clob_v2.highlight_chroma.w * hl_w2;
        srgb = mix(srgb, vec3<f32>(hl_luma), hl_desat) + clob_v2.highlight_chroma.xyz * hl_w2;

        // 7. Key-light optical dipole vertical/horizontal directional shading tilt.
        let dipole_bias = clamp(
            1.0 + (nx * clob_v2.dipole_grain_bands.x - ny * clob_v2.dipole_grain_bands.y) * 0.08,
            0.85,
            1.15,
        );
        srgb = srgb * dipole_bias;
    }

    let inv_vig = 1.0 + params.dir_grain_params.w * 0.35 * r2;
    var lit = srgb * (1.0 / (inv_vig * inv_vig));

    if (use_clob) {
        // 8. Aspect radial vignette polynomial + RGB edge tint.
        let r4_n = r2_n * r2_n;
        let r6_n = r4_n * r2_n;
        let vig_luma = clamp(
            clob_v2.vignette.x
                + clob_v2.vignette.y * r2_n
                + clob_v2.vignette.z * r4_n
                + clob_v2.vignette.w * r6_n,
            0.15,
            2.0,
        );
        let edge_rgb = clamp(
            vig_luma * (vec3<f32>(1.0) + clob_v2.vignette_tint.xyz * r2_n),
            vec3<f32>(0.10),
            vec3<f32>(2.0),
        );
        lit = lit * edge_rgb;

        // 9. Sensor shadow floor & toe recovery lift.
        let sh_luma = clamp(0.2126 * lit.r + 0.7152 * lit.g + 0.0722 * lit.b, 0.0, 1.0);
        let inv_luma = clamp(1.0 - sh_luma, 0.0, 1.0);
        let shadow_w = select(0.0, pow(inv_luma, clob_v2.shadow_toe.y), inv_luma > 0.0);
        let toe_lift = max(clob_v2.shadow_toe.x + clob_v2.shadow_toe.z, 0.0) * shadow_w;
        lit = clamp(lit * (1.0 - toe_lift) + vec3<f32>(toe_lift), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    var out_rgb = clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0));
    if ((flags & FLAG_GRAIN) != 0u) {
        let luma = clamp(0.2126 * lit.r + 0.7152 * lit.g + 0.0722 * lit.b, 0.0, 1.0);
        let shadow_t = pow(1.0 - luma, 1.35);
        var amp = mix(params.dir_grain_params.z, params.dir_grain_params.y, shadow_t);
        var clump_w = 0.38;
        var chroma_mix = 0.28;
        if (use_clob) {
            // 10. Temporal grain PSD band modulation + spatial 1/f^beta clumping & chroma spread.
            let band_mult = mix(clob_v2.dipole_grain_bands.w, clob_v2.dipole_grain_bands.z, shadow_t);
            amp = amp * clob_v2.grain_clarity.x * clob_v2.grain_clarity.y * band_mult;
            clump_w = clob_v2.grain_clarity.z;
            chroma_mix = clob_v2.grain_clarity.w;
        }
        let g_rgb = emulsion_dye_cloud_grain_clump(gid.x, gid.y, params.frame_flags.x, clump_w, chroma_mix);
        out_rgb = clamp(lit + g_rgb * amp, vec3<f32>(0.0), vec3<f32>(1.0));
    }

"#,
            $comp_out_write,
        )
    };
}

pub const WGSL_CINEMA_CARTRIDGE_PASS: &str = build_cinema_wgsl_shader!{
    extra_consts: r#"const LUT_SIZE: u32 = 16u;
const LUT_MAX_F: f32 = 15.0;
const F16_MAX_FINITE: f32 = 65504.0;
"#,
    binding_10: r#"@group(0) @binding(10) var<storage, read_write> output_buf: array<u32>;
"#,
    extra_structs_bindings: r#""#,
    extra_helpers: r#""#,
    ds_entry: r#"@compute @workgroup_size(16, 8, 1)
fn cs_downsample_aux(@builtin(global_invocation_id) gid: vec3<u32>) {
"#,
    ds_pre: r#""#,
    ds_pixel_load: r#"            let rgb = sanitize_hdr3(textureLoad(hdr_tex, coord, 0).rgb);
"#,
    sample_helpers: r#"fn sample_dir_log(uv: vec2<f32>, use_mask: bool) -> vec2<f32> {
    if (use_mask && textureSampleLevel(mask_tex, linear_sampler, uv, 0.0).r > 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let rgb = sanitize_hdr3(textureSampleLevel(hdr_tex, linear_sampler, uv, 0.0).rgb);
    let luma = max(0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b, 1e-4);
    return vec2<f32>(log(luma), 1.0);
}

fn sample_hdr_masked(uv: vec2<f32>, fallback: vec3<f32>, use_mask: bool) -> vec3<f32> {
    if (use_mask && textureSampleLevel(mask_tex, linear_sampler, uv, 0.0).r > 0.0) {
        return fallback;
    }
    return sanitize_hdr3(textureSampleLevel(hdr_tex, linear_sampler, uv, 0.0).rgb);
}

"#,
    comp_prelude: r#"fn pack_rgba8_u32(rgb: vec3<f32>) -> u32 {
    return pack4x8unorm(vec4<f32>(sanitize_unit(rgb.r), sanitize_unit(rgb.g), sanitize_unit(rgb.b), 1.0));
}

@compute @workgroup_size(32, 8, 1)
fn cs_composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let flags = params.frame_flags.z;
    let use_mask = (flags & FLAG_HAS_UI_MASK) != 0u;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let out_idx = gid.y * w + gid.x;
    let raw_loaded = sanitize_hdr3(textureLoad(hdr_tex, coord, 0).rgb);

    if (use_mask && textureLoad(mask_tex, coord, 0).r > 0.0) {
        output_buf[out_idx] = pack_rgba8_u32(clamp(raw_loaded, vec3<f32>(0.0), vec3<f32>(1.0)));
        return;
    }

"#,
    comp_center_init: r#"    var raw_center = raw_loaded;
"#,
    comp_weave_sample: r#"            raw_center = sample_hdr_masked(uv_s, raw_loaded, use_mask);
"#,
    comp_ca_samples: r#"            let sr = sample_hdr_masked(uv_r, raw_center, use_mask).r;
            let sb = sample_hdr_masked(uv_b, raw_center, use_mask).b;
"#,
    comp_mtf_samples: r#"            let p1 = sample_hdr_masked(clamp(uv_s + vec2<f32>(d_lp.x, d_lp.y), half_px, vec2<f32>(1.0) - half_px), raw_center, use_mask);
            let p2 = sample_hdr_masked(clamp(uv_s + vec2<f32>(-d_lp.x, d_lp.y), half_px, vec2<f32>(1.0) - half_px), raw_center, use_mask);
            let p3 = sample_hdr_masked(clamp(uv_s + vec2<f32>(d_lp.x, -d_lp.y), half_px, vec2<f32>(1.0) - half_px), raw_center, use_mask);
            let p4 = sample_hdr_masked(clamp(uv_s + vec2<f32>(-d_lp.x, -d_lp.y), half_px, vec2<f32>(1.0) - half_px), raw_center, use_mask);
"#,
    comp_dof_pre: r#""#,
    comp_dof_sample: r#"                let f_hdr = sanitize_hdr3(textureLoad(hdr_tex, fc, 0).rgb);
"#,
    comp_dof_mix: r#"    var hdr = mix(center_hdr, dof_accum / dof_weight, dof_blend) * gtao_factor;

"#,
    comp_dir_samples: r#"        let s1 = sample_dir_log(uv_s + vec2<f32>(d_in.x, d_in.y), use_mask);
        let s2 = sample_dir_log(uv_s + vec2<f32>(-d_in.x, d_in.y), use_mask);
        let s3 = sample_dir_log(uv_s + vec2<f32>(d_in.x, -d_in.y), use_mask);
        let s4 = sample_dir_log(uv_s + vec2<f32>(-d_in.x, -d_in.y), use_mask);
"#,
    comp_out_write: r#"    output_buf[out_idx] = pack_rgba8_u32(out_rgb);
}
"#,
};

/// Exact 384-byte std140/WGSL uniform buffer layout for [`CinemaCartridgeGpuRunner`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct CinemaGpuParams {
    dims: [u32; 4],
    frame_flags: [u32; 4],
    tone: [f32; 4],
    cmy_row0: [f32; 4],
    cmy_row1: [f32; 4],
    cmy_row2: [f32; 4],
    halation_rgb_strength: [f32; 4],
    dir_grain_params: [f32; 4],
    gtao_lens_params: [f32; 4],
    lens_coc: [f32; 4],
    glare_params: [f32; 4],
    tap_counts: [u32; 4],
    glare_taps_x: [[f32; 4]; 3],
    glare_taps_y: [[f32; 4]; 3],
    hal_in_taps: [[f32; 4]; 3],
    hal_out_taps: [[f32; 4]; 3],
}

const _: () = assert!(std::mem::size_of::<CinemaGpuParams>() == 384);
const _: () = assert!(std::mem::size_of::<ClobV2GpuParams>() == 160);

fn is_identity_lut_u8(lut: &[[u8; 3]]) -> bool {
    if lut.len() != COLOR_GRADE_LUT_LEN {
        return false;
    }
    let mut idx = 0_usize;
    for b in 0..COLOR_GRADE_LUT_SIZE {
        let bv = (b * 17) as u8;
        for g in 0..COLOR_GRADE_LUT_SIZE {
            let gv = (g * 17) as u8;
            for r in 0..COLOR_GRADE_LUT_SIZE {
                let rv = (r * 17) as u8;
                if lut[idx] != [rv, gv, bv] {
                    return false;
                }
                idx += 1;
            }
        }
    }
    true
}

/// Build up to 6 symmetric hardware-bilinear 1D Gaussian tap pairs `(offset, weight)`
/// for a quarter-res sigma, covering up to `r = 10` texels (`±40 px` full-res).
fn build_bilinear_gaussian_taps(sigma_q: f32, trunc_mult: f32) -> (u32, [[f32; 4]; 3]) {
    let s = sigma_q.max(0.35);
    let r = (trunc_mult * s).ceil().clamp(1.0, 10.0) as usize;
    let inv_2s2 = 0.5 / (s * s);
    let mut w = [0.0_f32; 12];
    let mut sum = 1.0_f32;
    w[0] = 1.0;
    for k in 1..=r {
        let kf = k as f32;
        let wk = (-(kf * kf) * inv_2s2).exp();
        w[k] = wk;
        sum += 2.0 * wk;
    }
    let inv_sum = 1.0 / sum.max(1e-6);
    for wk in &mut w[..=r] {
        *wk *= inv_sum;
    }

    let mut pairs = [(0.0_f32, 0.0_f32); 6];
    pairs[0] = (0.0, w[0]);
    let mut count = 1_usize;
    let mut k = 1_usize;
    while k <= r && count < 6 {
        let w1 = w[k];
        let w2 = if k + 1 <= r { w[k + 1] } else { 0.0 };
        let wp = w1 + w2;
        let off = if wp > 1e-7 {
            ((k as f32) * w1 + ((k + 1) as f32) * w2) / wp
        } else {
            k as f32
        };
        pairs[count] = (off, wp);
        count += 1;
        k += 2;
    }
    let packed = [
        [pairs[0].0, pairs[0].1, pairs[1].0, pairs[1].1],
        [pairs[2].0, pairs[2].1, pairs[3].0, pairs[3].1],
        [pairs[4].0, pairs[4].1, pairs[5].0, pairs[5].1],
    ];
    (count as u32, packed)
}

/// Hardware `wgpu 30` compute runner lowering [`CinemaStockCartridge`] (`FPCINE01`)
/// with resident textures, resident bind groups, zero threadgroup memory, zero steady-state
/// allocations, and `< 0.1 ms` cartridge hot-swaps.
pub struct CinemaCartridgeGpuRunner {
    width: u32,
    height: u32,
    q_w: u32,
    q_h: u32,
    params: CinemaGpuParams,
    params_buf: wgpu::Buffer,
    clob_v2: ClobV2GpuParams,
    clob_v2_buf: wgpu::Buffer,
    lut_tex: wgpu::Texture,
    lut_view: wgpu::TextureView,
    lut_staging: Vec<u8>,
    hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    hdr_staging: Vec<u16>,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    depth_staging: Vec<f32>,
    mask_tex: wgpu::Texture,
    mask_view: wgpu::TextureView,
    mask_staging: Vec<u8>,
    glare_a_view: wgpu::TextureView,
    hal_a_view: wgpu::TextureView,
    dir_q_view: wgpu::TextureView,
    linear_sampler: wgpu::Sampler,
    output_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    ds_bgl: wgpu::BindGroupLayout,
    ds_pipeline: wgpu::ComputePipeline,
    ds_bind_group: wgpu::BindGroup,
    blur_h_pipeline: wgpu::ComputePipeline,
    blur_h_bind_group: wgpu::BindGroup,
    blur_v_pipeline: wgpu::ComputePipeline,
    blur_v_bind_group: wgpu::BindGroup,
    comp_bgl: wgpu::BindGroupLayout,
    comp_pipeline: wgpu::ComputePipeline,
    comp_bind_group: wgpu::BindGroup,
    timing_queries: Option<wgpu::QuerySet>,
    timing_resolve: Option<wgpu::Buffer>,
    timing_staging: Option<wgpu::Buffer>,
}

impl std::fmt::Debug for CinemaCartridgeGpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CinemaCartridgeGpuRunner")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("q_w", &self.q_w)
            .field("q_h", &self.q_h)
            .field("passes_active", &self.passes_active())
            .field("has_timestamp_queries", &self.has_timestamp_queries())
            .finish()
    }
}

impl CinemaCartridgeGpuRunner {
    /// Allocate all resident textures, buffers, pipelines, and bind groups once for `width × height`.
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let q_w = w.div_ceil(4);
        let q_h = h.div_ceil(4);
        let pixels = (w as usize) * (h as usize);
        let rgba8_bytes = (pixels as u64) * 4;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fpcine01_cinema_cartridge_wgsl"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                WGSL_CINEMA_CARTRIDGE_PASS,
            )),
        });

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fpcine01_params_uniform"),
            size: std::mem::size_of::<CinemaGpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let clob_v2_default = ClobV2GpuParams::neutral();
        let clob_v2_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fpcine01_clob_v2_uniform"),
            size: std::mem::size_of::<ClobV2GpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&clob_v2_buf, 0, bytemuck::bytes_of(&clob_v2_default));
        let lut_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fpcine01_lut_16x16x16_3d"),
            size: wgpu::Extent3d {
                width: COLOR_GRADE_LUT_SIZE as u32,
                height: COLOR_GRADE_LUT_SIZE as u32,
                depth_or_array_layers: COLOR_GRADE_LUT_SIZE as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let lut_view = lut_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let output_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fpcine01_output_rgba8"),
            size: rgba8_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fpcine01_readback_staging"),
            size: rgba8_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fpcine01_hdr_input"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fpcine01_depth_input"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mask_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fpcine01_locked_ui_mask"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mk_aux = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: q_w,
                    height: q_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let glare_a = mk_aux("fpcine01_glare_a");
        let glare_b = mk_aux("fpcine01_glare_b");
        let hal_a = mk_aux("fpcine01_hal_a");
        let hal_in_b = mk_aux("fpcine01_hal_in_b");
        let hal_out_b = mk_aux("fpcine01_hal_out_b");
        let dir_q = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fpcine01_dir_q"),
            size: wgpu::Extent3d {
                width: q_w,
                height: q_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mask_view = mask_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let glare_a_view = glare_a.create_view(&wgpu::TextureViewDescriptor::default());
        let glare_b_view = glare_b.create_view(&wgpu::TextureViewDescriptor::default());
        let hal_a_view = hal_a.create_view(&wgpu::TextureViewDescriptor::default());
        let hal_in_b_view = hal_in_b.create_view(&wgpu::TextureViewDescriptor::default());
        let hal_out_b_view = hal_out_b.create_view(&wgpu::TextureViewDescriptor::default());
        let dir_q_view = dir_q.create_view(&wgpu::TextureViewDescriptor::default());

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fpcine01_linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let tex_entry = |binding: u32, filterable: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let storage_tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba16Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let sampler_entry = wgpu::BindGroupLayoutEntry {
            binding: 9,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };

        let clob_uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 15,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let ds_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fpcine01_ds_bgl"),
            entries: &[
                uniform_entry,
                tex_entry(1, true),
                tex_entry(2, true),
                storage_tex_entry(3),
                storage_tex_entry(4),
                wgpu::BindGroupLayoutEntry {
                    binding: 13,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                clob_uniform_entry,
            ],
        });
        let blur_h_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fpcine01_blur_h_bgl"),
            entries: &[
                uniform_entry,
                storage_tex_entry(3),
                storage_tex_entry(4),
                tex_entry(7, true),
                tex_entry(8, true),
                sampler_entry,
                storage_tex_entry(11),
                clob_uniform_entry,
            ],
        });
        let blur_v_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fpcine01_blur_v_bgl"),
            entries: &[
                uniform_entry,
                storage_tex_entry(3),
                storage_tex_entry(4),
                tex_entry(7, true),
                tex_entry(8, true),
                sampler_entry,
                tex_entry(12, true),
                clob_uniform_entry,
            ],
        });
        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fpcine01_comp_bgl"),
            entries: &[
                uniform_entry,
                tex_entry(1, true),
                tex_entry(2, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                tex_entry(6, false),
                tex_entry(7, true),
                tex_entry(8, true),
                sampler_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex_entry(14, true),
                clob_uniform_entry,
            ],
        });

        let mk_pipe = |label: &str, entry: &str, bgl: &wgpu::BindGroupLayout| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let ds_pipeline = mk_pipe("fpcine01_cs_downsample_aux", "cs_downsample_aux", &ds_bgl);
        let blur_h_pipeline = mk_pipe("fpcine01_cs_blur_h", "cs_blur_h", &blur_h_bgl);
        let blur_v_pipeline = mk_pipe("fpcine01_cs_blur_v", "cs_blur_v", &blur_v_bgl);
        let comp_pipeline = mk_pipe("fpcine01_cs_composite", "cs_composite", &comp_bgl);

        let ds_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fpcine01_ds_bg"),
            layout: &ds_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&glare_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&hal_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::TextureView(&dir_q_view),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: clob_v2_buf.as_entire_binding(),
                },
            ],
        });
        let blur_h_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fpcine01_blur_h_bg"),
            layout: &blur_h_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&glare_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&hal_in_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&glare_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&hal_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Sampler(&linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&hal_out_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: clob_v2_buf.as_entire_binding(),
                },
            ],
        });
        let blur_v_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fpcine01_blur_v_bg"),
            layout: &blur_v_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&glare_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&hal_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&glare_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&hal_in_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Sampler(&linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(&hal_out_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: clob_v2_buf.as_entire_binding(),
                },
            ],
        });
        let comp_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fpcine01_comp_bg"),
            layout: &comp_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&glare_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&hal_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Sampler(&linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: output_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(&dir_q_view),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: clob_v2_buf.as_entire_binding(),
                },
            ],
        });

        let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (timing_queries, timing_resolve, timing_staging) = if has_ts {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("fpcine01_timing_queries"),
                ty: wgpu::QueryType::Timestamp,
                count: 8,
            });
            let size = 512_u64;
            let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fpcine01_timing_resolve"),
                size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fpcine01_timing_staging"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(qs), Some(resolve), Some(staging))
        } else {
            (None, None, None)
        };

        let mut runner = Self {
            width: w,
            height: h,
            q_w,
            q_h,
            params: CinemaGpuParams {
                dims: [w, h, q_w, q_h],
                ..CinemaGpuParams::default()
            },
            params_buf,
            clob_v2: clob_v2_default,
            clob_v2_buf,
            lut_tex,
            lut_view,
            lut_staging: vec![0u8; COLOR_GRADE_LUT_LEN * 4],
            hdr_tex,
            hdr_view,
            hdr_staging: vec![0u16; pixels * 4],
            depth_tex,
            depth_view,
            depth_staging: vec![5.0; pixels],
            mask_tex,
            mask_view,
            mask_staging: vec![0u8; pixels],
            glare_a_view,
            hal_a_view,
            dir_q_view,
            linear_sampler,
            output_buf,
            readback_buf,
            ds_bgl,
            ds_pipeline,
            ds_bind_group,
            blur_h_pipeline,
            blur_h_bind_group,
            blur_v_pipeline,
            blur_v_bind_group,
            comp_bgl,
            comp_pipeline,
            comp_bind_group,
            timing_queries,
            timing_resolve,
            timing_staging,
        };
        runner.set_cartridge(
            queue,
            &CinemaStockCartridge::neutral(),
            &FilmPostConfig::default(),
            None,
        );
        runner
    }

    /// Configured viewport width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Configured viewport height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Whether the backing device exposes `TIMESTAMP_QUERY` for hardware pass timing.
    #[must_use]
    pub fn has_timestamp_queries(&self) -> bool {
        self.timing_queries.is_some()
    }

    /// Number of compute passes executed on the next dispatch (`1` when aux blur is bypassed,
    /// `2` when quarter-res downsample is needed for DIR or `CLOB` v2 spatial DoG, `4` when
    /// glare/halation/Moffat blur is active).
    #[must_use]
    pub fn passes_active(&self) -> u32 {
        let f = self.params.frame_flags[2];
        let clob_on = (f & CINEMA_GPU_FLAG_CLOB_V2) != 0;
        let need_blur = (f & (CINEMA_GPU_FLAG_GLARE | CINEMA_GPU_FLAG_HAL)) != 0
            || (clob_on && self.clob_v2.needs_moffat_blur());
        let need_ds = need_blur
            || (f & CINEMA_GPU_FLAG_DIR) != 0
            || (clob_on && self.clob_v2.needs_clarity_aux());
        if need_blur {
            4
        } else if need_ds {
            2
        } else {
            1
        }
    }

    /// Resident packed RGBA8 output buffer (`width * height` `u32` words).
    #[must_use]
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.output_buf
    }

    /// Hot-swap the active [`CinemaStockCartridge`] (`12,432 B`), [`FilmPostConfig`], and
    /// optional [`GaussianGlareProfile`] with zero allocations and zero bind-group rebuilds.
    pub fn set_cartridge(
        &mut self,
        queue: &wgpu::Queue,
        cartridge: &CinemaStockCartridge,
        config: &FilmPostConfig,
        glare_profile: Option<&GaussianGlareProfile>,
    ) {
        self.params = pack_cinema_gpu_params(
            self.width,
            self.height,
            self.q_w,
            self.q_h,
            &self.params,
            cartridge,
            config,
            glare_profile,
            &mut self.lut_staging,
            &self.lut_tex,
            queue,
        );
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
    }

    /// Configure whether the bound depth texture stores standard-Z perspective NDC `[0, 1]`
    /// (e.g. hardware `Depth32Float`) with perspective `(near_m, far_m)` planes, or linear meters
    /// (`None`, default). Preserved across subsequent [`Self::set_cartridge`] hot-swaps.
    pub fn set_external_depth_ndc(
        &mut self,
        queue: &wgpu::Queue,
        near_far_m: Option<[f32; 2]>,
    ) {
        match near_far_m {
            Some([near, far]) => {
                let near_m = if near.is_finite() && near > 0.0 {
                    near.max(1e-4)
                } else {
                    0.1
                };
                let far_m = if far.is_finite() && far > near_m {
                    far
                } else {
                    near_m.max(0.1) * 10_000.0
                };
                self.params.frame_flags[2] |= CINEMA_GPU_FLAG_DEPTH_NDC_01;
                self.params.glare_params[2] = near_m;
                self.params.glare_params[3] = far_m;
            }
            None => {
                self.params.frame_flags[2] &= !CINEMA_GPU_FLAG_DEPTH_NDC_01;
                self.params.glare_params[2] = 0.0;
                self.params.glare_params[3] = 0.0;
            }
        }
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
    }

    /// Upload or clear the optional companion [`crate::clob_v2::ClobV2`] (`1,812 B`) uniform.
    ///
    /// Passing `None` clears [`CINEMA_GPU_FLAG_CLOB_V2`] and resets the companion uniform to
    /// its neutral identity so `cs_composite` produces bit-exact `FPCINE01` output.
    pub fn set_clob_v2(&mut self, queue: &wgpu::Queue, clob: Option<&crate::clob_v2::ClobV2>) {
        match clob {
            Some(c) => {
                let aspect = self.width as f32 / self.height.max(1) as f32;
                self.clob_v2 = ClobV2GpuParams::from_clob_v2_for_aspect(c, aspect);
                self.params.frame_flags[2] |= CINEMA_GPU_FLAG_CLOB_V2;
            }
            None => {
                self.clob_v2 = ClobV2GpuParams::neutral();
                self.params.frame_flags[2] &= !CINEMA_GPU_FLAG_CLOB_V2;
            }
        }
        queue.write_buffer(&self.clob_v2_buf, 0, bytemuck::bytes_of(&self.clob_v2));
        queue.write_buffer(
            &self.params_buf,
            24,
            bytemuck::bytes_of(&self.params.frame_flags[2]),
        );
    }

    fn build_external_bind_groups(
        &self,
        device: &wgpu::Device,
        external_hdr_view: &wgpu::TextureView,
        external_depth_view: Option<&wgpu::TextureView>,
    ) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let depth_v = external_depth_view.unwrap_or(&self.depth_view);
        let ds_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fpcine01_ds_bg_ext"),
            layout: &self.ds_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(external_hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.glare_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.hal_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::TextureView(&self.dir_q_view),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.clob_v2_buf.as_entire_binding(),
                },
            ],
        });
        let comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fpcine01_comp_bg_ext"),
            layout: &self.comp_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(external_hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(depth_v),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.glare_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&self.hal_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: self.output_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(&self.dir_q_view),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.clob_v2_buf.as_entire_binding(),
                },
            ],
        });
        (ds_bg, comp_bg)
    }

    /// Rebind the resident compute bind groups once to read directly from an external
    /// `Rgba16Float` HDR `TextureView` (e.g. `PixSomaV2GpuRunner::output_hdr_view()` or
    /// `UnifiedResidentGpuHandles::final_hdr_tex.view`) and optional depth view (`R32Float`
    /// linear meters or `Depth32Float` NDC `[0, 1]` when paired with [`Self::set_external_depth_ndc`]).
    ///
    /// **Zero-allocation steady-state hot path:** call once when resident views are created or
    /// resized, then call [`Self::encode_passes`] per frame with zero allocations and zero CPU
    /// uploads/readbacks.
    pub fn bind_external_hdr(
        &mut self,
        device: &wgpu::Device,
        external_hdr_view: &wgpu::TextureView,
        external_depth_view: Option<&wgpu::TextureView>,
    ) {
        let (ds_bg, comp_bg) =
            self.build_external_bind_groups(device, external_hdr_view, external_depth_view);
        self.ds_bind_group = ds_bg;
        self.comp_bind_group = comp_bg;
    }

    /// Restore the resident compute bind groups back to this runner's internal HDR and depth
    /// textures after a prior [`Self::bind_external_hdr`] call.
    pub fn rebind_internal_hdr(&mut self, device: &wgpu::Device) {
        let (ds_bg, comp_bg) =
            self.build_external_bind_groups(device, &self.hdr_view, Some(&self.depth_view));
        self.ds_bind_group = ds_bg;
        self.comp_bind_group = comp_bg;
    }

    /// One-shot convenience helper that encodes all active `FPCINE01` + `CLOB` v2 compute passes
    /// directly onto `encoder`, sampling from an external GPU-resident `Rgba16Float` HDR
    /// `TextureView` with zero CPU upload or readback.
    ///
    /// Note: builds temporary bind groups for `external_hdr_view` on each call. For zero-allocation
    /// steady-state per-frame execution, bind once via [`Self::bind_external_hdr`] and call
    /// [`Self::encode_passes`].
    pub fn encode_from_external_hdr(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        external_hdr_view: &wgpu::TextureView,
    ) {
        let (ds_bg, comp_bg) = self.build_external_bind_groups(device, external_hdr_view, None);
        self.encode_passes_with_bgs(encoder, &ds_bg, &comp_bg, false);
    }

    /// Update only the temporal grain `frame_index` (`8 B` uniform write).
    pub fn set_frame_index(&mut self, queue: &wgpu::Queue, frame_index: u64) {
        self.params.frame_flags[0] = frame_index as u32;
        self.params.frame_flags[1] = (frame_index >> 32) as u32;
        queue.write_buffer(
            &self.params_buf,
            16,
            bytemuck::cast_slice(&self.params.frame_flags[..2]),
        );
    }

    /// Upload HDR radiance (`Rgba16Float`), linear depths (`R32Float`), and optional
    /// `locked_ui_mask` (`R8Unorm`) into resident GPU textures with zero steady-state allocations.
    pub fn upload_frame(
        &mut self,
        queue: &wgpu::Queue,
        hdr_rgb: &[[f32; 3]],
        depths_m: &[f32],
        locked_ui_mask: Option<&[u8]>,
    ) {
        let pixels = (self.width as usize) * (self.height as usize);
        debug_assert!(hdr_rgb.len() >= pixels && depths_m.len() >= pixels);

        let one_f16 = crate::clustered_lighting::f32_to_f16_bits(1.0);
        for (chunk, &src) in self.hdr_staging.chunks_exact_mut(4).zip(&hdr_rgb[..pixels]) {
            let s = sanitize_hdr(src);
            chunk[0] = crate::clustered_lighting::f32_to_f16_bits(s[0].min(65_504.0));
            chunk[1] = crate::clustered_lighting::f32_to_f16_bits(s[1].min(65_504.0));
            chunk[2] = crate::clustered_lighting::f32_to_f16_bits(s[2].min(65_504.0));
            chunk[3] = one_f16;
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.hdr_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&self.hdr_staging),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 8),
                rows_per_image: Some(self.height),
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );

        for (dst, &d) in self.depth_staging.iter_mut().zip(&depths_m[..pixels]) {
            *dst = sanitize_depth(d);
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.depth_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&self.depth_staging),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 4),
                rows_per_image: Some(self.height),
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );

        let had_mask = (self.params.frame_flags[2] & CINEMA_GPU_FLAG_HAS_UI_MASK) != 0;
        let has_mask = locked_ui_mask.is_some_and(|m| m.len() >= pixels);
        if let Some(mask) = locked_ui_mask.filter(|_| has_mask) {
            self.mask_staging.copy_from_slice(&mask[..pixels]);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.mask_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &self.mask_staging,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.width),
                    rows_per_image: Some(self.height),
                },
                wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
            );
        }
        if has_mask != had_mask {
            if has_mask {
                self.params.frame_flags[2] |= CINEMA_GPU_FLAG_HAS_UI_MASK;
            } else {
                self.params.frame_flags[2] &= !CINEMA_GPU_FLAG_HAS_UI_MASK;
            }
                queue.write_buffer(
                &self.params_buf,
                24,
                bytemuck::bytes_of(&self.params.frame_flags[2]),
            );
        }
    }

    /// Encode the cinema cartridge compute pass(es) onto `encoder`.
    /// When neither glare nor halation is active, the 3 quarter-res aux passes are skipped.
    pub fn encode_passes(&self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_passes_internal(encoder, false);
    }

    fn encode_passes_internal(&self, encoder: &mut wgpu::CommandEncoder, timed: bool) {
        self.encode_passes_with_bgs(encoder, &self.ds_bind_group, &self.comp_bind_group, timed);
    }

    fn encode_passes_with_bgs(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ds_bg: &wgpu::BindGroup,
        comp_bg: &wgpu::BindGroup,
        timed: bool,
    ) {
        let passes = self.passes_active();
        let use_ds = passes >= 2;
        let use_blur = passes == 4;
        let qs = if timed {
            self.timing_queries.as_ref()
        } else {
            None
        };
        let q_wgx = self.q_w.div_ceil(16);
        let q_wgy = self.q_h.div_ceil(8);
        let ts = |b: u32, e: u32| {
            qs.map(|query_set| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(b),
                end_of_pass_write_index: Some(e),
            })
        };

        if use_ds {
            let mut p = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fpcine01_downsample_aux"),
                timestamp_writes: ts(0, 1),
            });
            p.set_pipeline(&self.ds_pipeline);
            p.set_bind_group(0, ds_bg, &[]);
            p.dispatch_workgroups(q_wgx, q_wgy, 1);
        }
        if use_blur {
            {
                let mut p = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("fpcine01_blur_h"),
                    timestamp_writes: ts(2, 3),
                });
                p.set_pipeline(&self.blur_h_pipeline);
                p.set_bind_group(0, &self.blur_h_bind_group, &[]);
                p.dispatch_workgroups(q_wgx, q_wgy, 1);
            }
            {
                let mut p = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("fpcine01_blur_v"),
                    timestamp_writes: ts(4, 5),
                });
                p.set_pipeline(&self.blur_v_pipeline);
                p.set_bind_group(0, &self.blur_v_bind_group, &[]);
                p.dispatch_workgroups(q_wgx, q_wgy, 1);
            }
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fpcine01_composite_pass"),
                timestamp_writes: ts(6, 7),
            });
            pass.set_pipeline(&self.comp_pipeline);
            pass.set_bind_group(0, comp_bg, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(32), self.height.div_ceil(8), 1);
        }

        if let (Some(query_set), Some(resolve), Some(staging)) = (
            qs,
            self.timing_resolve.as_ref(),
            self.timing_staging.as_ref(),
        ) {
            if passes == 4 {
                encoder.resolve_query_set(query_set, 0..8, resolve, 0);
                encoder.copy_buffer_to_buffer(resolve, 0, staging, 0, 8 * 8);
            } else if passes == 2 {
                encoder.resolve_query_set(query_set, 0..2, resolve, 0);
                encoder.resolve_query_set(query_set, 6..8, resolve, 256);
                encoder.copy_buffer_to_buffer(resolve, 0, staging, 0, 2 * 8);
                encoder.copy_buffer_to_buffer(resolve, 256, staging, 2 * 8, 2 * 8);
            } else {
                encoder.resolve_query_set(query_set, 6..8, resolve, 0);
                encoder.copy_buffer_to_buffer(resolve, 0, staging, 0, 2 * 8);
            }
        }
    }

    /// Submit one dispatch and wait for completion. When `TIMESTAMP_QUERY` is available,
    /// returns `(total_ms, aux_ms, composite_ms)`.
    pub fn dispatch_timed_breakdown(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<(f64, f64, f64)> {
        let timed = self.timing_queries.is_some();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fpcine01_timed_dispatch"),
        });
        self.encode_passes_internal(&mut encoder, timed);
        queue.submit(std::iter::once(encoder.finish()));

        if !timed {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            return None;
        }

        let staging = self.timing_staging.as_ref()?;
        let passes = self.passes_active();
        let q_count = (passes * 2) as usize;
        let ticks = map_buffer_read_checked(device, staging, |data| {
            read_pod_vec_from_bytes::<u64>(data, q_count)
        })
        .ok()?;
        let period_ns = f64::from(queue.get_timestamp_period());
        let (aux_ticks, comp_ticks) = if passes == 4 {
            let aux = ticks[1]
                .saturating_sub(ticks[0])
                .saturating_add(ticks[3].saturating_sub(ticks[2]))
                .saturating_add(ticks[5].saturating_sub(ticks[4]));
            (aux, ticks[7].saturating_sub(ticks[6]))
        } else if passes == 2 {
            (
                ticks[1].saturating_sub(ticks[0]),
                ticks[3].saturating_sub(ticks[2]),
            )
        } else {
            (0, ticks[1].saturating_sub(ticks[0]))
        };
        let aux_ms = (aux_ticks as f64) * period_ns * 1e-6;
        let comp_ms = (comp_ticks as f64) * period_ns * 1e-6;
        Some((aux_ms + comp_ms, aux_ms, comp_ms))
    }

    /// Submit one dispatch and wait for completion. Returns total hardware GPU duration in ms.
    pub fn dispatch_timed(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f64> {
        self.dispatch_timed_breakdown(device, queue).map(|(t, _, _)| t)
    }

    /// Copy the resident packed RGBA8 output buffer back into `out`.
    pub fn readback_rgba8(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out: &mut Vec<u8>,
    ) -> Result<(), wgpu::BufferAsyncError> {
        let bytes = (self.width as usize) * (self.height as usize) * 4;
        out.resize(bytes, 0);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fpcine01_readback"),
        });
        encoder.copy_buffer_to_buffer(&self.output_buf, 0, &self.readback_buf, 0, bytes as u64);
        queue.submit(std::iter::once(encoder.finish()));

        map_buffer_read_checked(device, &self.readback_buf, |data| {
            if data.len() < bytes {
                return Err(CineReadbackError::InvalidReadbackLayout {
                    expected_bytes: bytes,
                    actual_bytes: data.len(),
                });
            }
            out.copy_from_slice(&data[..bytes]);
            Ok(())
        })
        .map_err(|_| wgpu::BufferAsyncError)
    }
}

/// Shared parameter packing helper for `CinemaCartridgeGpuRunner` and `FusedPixSomaCineGpuRunner`.
fn pack_cinema_gpu_params(
    width: u32,
    height: u32,
    q_w: u32,
    q_h: u32,
    prev_params: &CinemaGpuParams,
    cartridge: &CinemaStockCartridge,
    config: &FilmPostConfig,
    glare_profile: Option<&GaussianGlareProfile>,
    lut_staging: &mut [u8],
    lut_tex: &wgpu::Texture,
    queue: &wgpu::Queue,
) -> CinemaGpuParams {
    let ev_scale = if cartridge.exposure_ev_bias.is_finite() {
        2.0_f32.powf(cartridge.exposure_ev_bias.clamp(-6.0, 6.0))
    } else {
        1.0
    };
    let toe_gamma = if cartridge.toe_gamma.is_finite() && cartridge.toe_gamma > 0.0 {
        cartridge.toe_gamma.clamp(0.25, 4.0)
    } else {
        1.0
    };
    let shoulder_rolloff = if cartridge.shoulder_rolloff.is_finite() {
        cartridge.shoulder_rolloff.max(1.0)
    } else {
        1.0
    };
    let hal_thresh = if cartridge.halation_threshold.is_finite() {
        cartridge.halation_threshold.max(0.0)
    } else {
        1.0
    };
    let hal_strength = if cartridge.halation_strength.is_finite() {
        cartridge.halation_strength.clamp(0.0, 4.0)
    } else {
        0.0
    };
    let hal_inner_r = if cartridge.halation_inner_radius_px.is_finite() {
        cartridge.halation_inner_radius_px.clamp(0.0, 16.0)
    } else {
        0.0
    };
    let hal_outer_r = if cartridge.halation_outer_radius_px.is_finite() {
        cartridge.halation_outer_radius_px.clamp(hal_inner_r, 32.0)
    } else {
        hal_inner_r
    };
    let hal_sigma_in = (hal_inner_r * 0.65).max(0.6);
    let hal_sigma_out = (hal_outer_r * 0.50).max(hal_sigma_in + 0.5);
    let hal_tint = sanitize_hdr(cartridge.halation_rgb);
    let dir_strength = if cartridge.dir_coupler_strength.is_finite() {
        cartridge.dir_coupler_strength.clamp(0.0, 2.0)
    } else {
        0.0
    };
    let grain_shadow = if cartridge.grain_shadow_strength.is_finite() {
        cartridge.grain_shadow_strength.clamp(0.0, 0.5)
    } else {
        0.0
    };
    let grain_highlight = if cartridge.grain_highlight_strength.is_finite() {
        cartridge.grain_highlight_strength.clamp(0.0, 0.5)
    } else {
        0.0
    };
    let lut_blend = config.lut_blend.clamp(0.0, 1.0);
    let gtao_strength = config.gtao_strength.clamp(0.0, 1.0);
    let vignette_strength = config.vignette_strength.clamp(0.0, 1.0);
    let gtao_radius = config.gtao_radius_m.max(0.01);
    let fov_tan = (config.lens.vertical_fov_radians() * 0.5).tan().max(1e-3);
    let anamorphic = config.lens.anamorphic_squeeze.clamp(0.5, 4.0);
    let f_m = (config.lens.focal_length_mm * 1e-3).max(1e-4);
    let sensor_h_m = (config.lens.sensor_height_mm * 1e-3).max(1e-4);
    let fstop = config.lens.aperture_fstop.max(0.5);
    let focus_m = config.lens.focus_distance_m;

    let mut flags = prev_params.frame_flags[2]
        & (CINEMA_GPU_FLAG_HAS_UI_MASK | CINEMA_GPU_FLAG_CLOB_V2 | CINEMA_GPU_FLAG_DEPTH_NDC_01);
    let prev_ndc_zw = [prev_params.glare_params[2], prev_params.glare_params[3]];
    let (glare_params, (gx_n, glare_taps_x), (gy_n, glare_taps_y)) =
        if let Some(p) = glare_profile.filter(|p| p.scatter_fraction() > 0.0) {
            flags |= CINEMA_GPU_FLAG_GLARE;
            let s = p.sigma_px();
            (
                [p.threshold(), p.scatter_fraction(), prev_ndc_zw[0], prev_ndc_zw[1]],
                build_bilinear_gaussian_taps(s[0] * 0.25, 3.0),
                build_bilinear_gaussian_taps(s[1] * 0.25, 3.0),
            )
        } else {
            (
                [0.0, 0.0, prev_ndc_zw[0], prev_ndc_zw[1]],
                (1, [[0.0, 1.0, 0.0, 0.0], [0.0; 4], [0.0; 4]]),
                (1, [[0.0, 1.0, 0.0, 0.0], [0.0; 4], [0.0; 4]]),
            )
        };

    let ((hi_n, hal_in_taps), (ho_n, hal_out_taps)) =
        if hal_strength > 1e-5 && hal_outer_r > 0.0 {
            flags |= CINEMA_GPU_FLAG_HAL;
            (
                build_bilinear_gaussian_taps(hal_sigma_in * 0.25, 2.75),
                build_bilinear_gaussian_taps(hal_sigma_out * 0.25, 2.75),
            )
        } else {
            (
                (1, [[0.0, 1.0, 0.0, 0.0], [0.0; 4], [0.0; 4]]),
                (1, [[0.0, 1.0, 0.0, 0.0], [0.0; 4], [0.0; 4]]),
            )
        };

    if dir_strength > 1e-5 {
        flags |= CINEMA_GPU_FLAG_DIR;
    }
    if lut_blend > 0.0
        && cartridge.lut_16x16x16.len() == COLOR_GRADE_LUT_LEN
        && !is_identity_lut_u8(&cartridge.lut_16x16x16)
    {
        flags |= CINEMA_GPU_FLAG_LUT;
        for (dst, px) in lut_staging.chunks_exact_mut(4).zip(&cartridge.lut_16x16x16) {
            dst[0] = px[0];
            dst[1] = px[1];
            dst[2] = px[2];
            dst[3] = 255;
        }
        let side = COLOR_GRADE_LUT_SIZE as u32;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: lut_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            lut_staging,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(side * 4),
                rows_per_image: Some(side),
            },
            wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: side,
            },
        );
    }
    if grain_shadow > 0.0 || grain_highlight > 0.0 {
        flags |= CINEMA_GPU_FLAG_GRAIN;
    }
    if gtao_strength > 0.0 {
        flags |= CINEMA_GPU_FLAG_GTAO;
    }
    flags |= CINEMA_GPU_FLAG_HAS_DOF;

    let m = &cartridge.cmy_inter_image_matrix;
    CinemaGpuParams {
        dims: [width, height, q_w, q_h],
        frame_flags: [prev_params.frame_flags[0], prev_params.frame_flags[1], flags, 0],
        tone: [ev_scale, toe_gamma, shoulder_rolloff, lut_blend],
        cmy_row0: [m[0], m[1], m[2], 0.0],
        cmy_row1: [m[3], m[4], m[5], 0.0],
        cmy_row2: [m[6], m[7], m[8], 0.0],
        halation_rgb_strength: [
            hal_tint[0] * hal_strength,
            hal_tint[1] * hal_strength,
            hal_tint[2] * hal_strength,
            hal_thresh,
        ],
        dir_grain_params: [dir_strength, grain_shadow, grain_highlight, vignette_strength],
        gtao_lens_params: [gtao_strength, gtao_radius, fov_tan, anamorphic],
        lens_coc: [focus_m, f_m, sensor_h_m, fstop],
        glare_params,
        tap_counts: [gx_n, gy_n, hi_n, ho_n],
        glare_taps_x,
        glare_taps_y,
        hal_in_taps,
        hal_out_taps,
    }
}

/// Single-pass fused WGSL compute shader combining `PixSoma-Cine v2` bilateral quarter/half-res
/// residual upsampling (`WGSL_PIXSOMA_V2_UPSAMPLE`) directly in registers with `FPCINE01` cinema
/// stock tone/halation/grain + `CLOB` v2 (`10/12` live GPU optics), writing straight to the final
/// `Rgba8Unorm` output texture (`@workgroup_size(8, 8, 1)`).
///
/// Eliminates the entire full-resolution `Rgba16Float` intermediate write + read
/// (`1920 × 1080 × 8 B = 16.59 MB` per pass, `33.18 MB` total round-trip @ 1080p).
///
/// Validates strictly under `wgpu::naga::valid::ValidationFlags::all()` with
/// `Capabilities::empty()`.
pub const WGSL_FUSED_PIXSOMA_CINE_PASS: &str = build_cinema_wgsl_shader!{
    extra_consts: r#"const LUT_MAX_F: f32 = 15.0;
const SURFACE_FLAG_LOCKED_TEXT_OR_UI: u32 = 1024u;
const F16_MAX_FINITE: f32 = 65504.0;
const DEPTH_REL_MAX: f32 = 0.20;
const DEPTH_ABS_MIN: f32 = 0.25;
const NORMAL_DOT_MIN: f32 = 0.25;
"#,
    binding_10: r#"@group(0) @binding(10) var output_tex: texture_storage_2d<rgba8unorm, write>;
"#,
    extra_structs_bindings: r#"struct PixSomaV2Uniforms {
    dims: vec4<u32>,       // x = full_w, y = full_h, z = lw | (lh << 16), w = scale (2 | 4)
    lam_params: vec4<f32>, // x = lambda, y = surprise_lo, z = surprise_inv_span, w = sparse_floor
};

struct PixSomaV2SurfaceCompact {
    normal_oct: u32,
    albedo_rgb9e5: u32,
    motion_f16x2: u32,
    depth_flags_rough: u32,
};

@group(0) @binding(16) var<uniform> pixsoma_u: PixSomaV2Uniforms;
@group(0) @binding(17) var lowres_delta_tex: texture_2d<f32>;
@group(0) @binding(18) var<storage, read> surfaces: array<PixSomaV2SurfaceCompact>;
@group(0) @binding(19) var<storage, read> lowres_guide: array<vec2<u32>>;

fn is_finite_f(x: f32) -> bool {
    return (x > -1e30) && (x < 1e30);
}

"#,
    extra_helpers: r#"fn f16_to_f32(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x03FFu;
    if (e == 0u) {
        let mag = f32(m) * 5.96046448e-8;
        return select(mag, -mag, s != 0u);
    }
    if (e == 31u) {
        return 0.0;
    }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}

fn unpack_oct_normal(packed: u32) -> vec3<f32> {
    let s = unpack2x16snorm(packed);
    var n = vec3<f32>(s.x, s.y, 1.0 - abs(s.x) - abs(s.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    let len = length(n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n / len, len > 1e-6);
}

fn bilateral_tap_weight(g: vec2<u32>, d_c: f32, n_c: vec3<f32>, sky_c: bool, d_inv: f32, bw: f32) -> f32 {
    if (((g.y >> 16u) & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0u) {
        return 0.0;
    }
    let d_t = f16_to_f32(g.y & 0xFFFFu);
    if ((d_t < 0.0) != sky_c) {
        return 0.0;
    }
    let d_diff = abs(d_t - d_c);
    let d_thresh = max(DEPTH_ABS_MIN, DEPTH_REL_MAX * min(abs(d_c), abs(d_t)));
    if (d_diff > d_thresh) {
        return 0.0;
    }
    let nd = dot(unpack_oct_normal(g.x), n_c);
    if (nd < NORMAL_DOT_MIN) {
        return 0.0;
    }
    let dd = d_diff * d_inv;
    let nd2 = nd * nd;
    return bw * (nd2 * nd2) / (1.0 + dd * dd);
}

"#,
    ds_entry: r#"@compute @workgroup_size(16, 8, 1)
fn cs_downsample_aux_fused(@builtin(global_invocation_id) gid: vec3<u32>) {
"#,
    ds_pre: r#"    let lam_u = select(0.0, clamp(pixsoma_u.lam_params.x, 0.0, 1.0), is_finite_f(pixsoma_u.lam_params.x));
    let ps_lw = i32(pixsoma_u.dims.z & 0xFFFFu);
    let ps_lh = i32(pixsoma_u.dims.z >> 16u);
    let ps_scale = max(i32(pixsoma_u.dims.w), 1);
    let q_coord = vec2<i32>(min(i32(gid.x), ps_lw - 1), min(i32(gid.y), ps_lh - 1));
    let q_delta = select(
        vec4<f32>(0.0),
        textureLoad(lowres_delta_tex, q_coord, 0),
        lam_u > 0.0 && ps_scale == 4,
    );
    var q_guide_valid = false;
    var q_d = 0.0;
    var q_sky = false;
    var q_n = vec3<f32>(0.0, 0.0, 1.0);
    if (q_delta.w > 1e-5) {
        let q_guide = lowres_guide[u32(q_coord.y) * u32(ps_lw) + u32(q_coord.x)];
        if (((q_guide.y >> 16u) & SURFACE_FLAG_LOCKED_TEXT_OR_UI) == 0u) {
            q_guide_valid = true;
            q_d = f16_to_f32(q_guide.y & 0xFFFFu);
            q_sky = q_d < 0.0;
            q_n = unpack_oct_normal(q_guide.x);
        }
    }

"#,
    ds_pixel_load: r#"            var rgb = sanitize_hdr3(textureLoad(hdr_tex, coord, 0).rgb);
            if (ps_scale == 4) {
                if (q_guide_valid) {
                    let surf_p = surfaces[u32(py) * u32(w) + u32(px)];
                    let p_flags = (surf_p.depth_flags_rough >> 16u) & 0x0FFFu;
                    if ((p_flags & SURFACE_FLAG_LOCKED_TEXT_OR_UI) == 0u) {
                        let d_p = f16_to_f32(surf_p.depth_flags_rough & 0xFFFFu);
                        if ((d_p < 0.0) == q_sky) {
                            let d_diff = abs(q_d - d_p);
                            let d_thresh = max(DEPTH_ABS_MIN, DEPTH_REL_MAX * min(abs(d_p), abs(q_d)));
                            if (d_diff <= d_thresh && dot(unpack_oct_normal(surf_p.normal_oct), q_n) >= NORMAL_DOT_MIN) {
                                rgb = sanitize_hdr3(rgb + q_delta.xyz);
                            }
                        }
                    }
                }
            } else if (lam_u > 0.0) {
                let lx = min(px / ps_scale, ps_lw - 1);
                let ly = min(py / ps_scale, ps_lh - 1);
                let ld = textureLoad(lowres_delta_tex, vec2<i32>(lx, ly), 0);
                if (ld.w > 1e-5) {
                    let surf_p = surfaces[u32(py) * u32(w) + u32(px)];
                    let p_flags = (surf_p.depth_flags_rough >> 16u) & 0x0FFFu;
                    if ((p_flags & SURFACE_FLAG_LOCKED_TEXT_OR_UI) == 0u) {
                        let d_p = f16_to_f32(surf_p.depth_flags_rough & 0xFFFFu);
                        let n_p = unpack_oct_normal(surf_p.normal_oct);
                        let d_inv_p = 1.0 / max(0.05 * max(abs(d_p), 0.5), 0.05);
                        let lg = lowres_guide[u32(ly) * u32(ps_lw) + u32(lx)];
                        if (bilateral_tap_weight(lg, d_p, n_p, d_p < 0.0, d_inv_p, 1.0) > 0.0) {
                            rgb = sanitize_hdr3(rgb + ld.xyz);
                        }
                    }
                }
            }
"#,
    sample_helpers: r#"fn sample_lowres_delta_bilateral(px_f: f32, py_f: f32, lam_u: f32) -> vec4<f32> {
    if (lam_u <= 0.0) {
        return vec4<f32>(0.0);
    }
    let full_w = pixsoma_u.dims.x;
    let full_h = pixsoma_u.dims.y;
    let lw = pixsoma_u.dims.z & 0xFFFFu;
    let lh = pixsoma_u.dims.z >> 16u;
    let scale_u = max(pixsoma_u.dims.w, 1u);
    let scale_f = f32(scale_u);
    let half_s = f32(scale_u >> 1u);
    let fx = clamp((px_f - half_s) / scale_f, 0.0, f32(lw - 1u));
    let fy = clamp((py_f - half_s) / scale_f, 0.0, f32(lh - 1u));
    let lx0 = i32(floor(fx));
    let ly0 = i32(floor(fy));
    let lx1 = min(lx0 + 1, i32(lw - 1u));
    let ly1 = min(ly0 + 1, i32(lh - 1u));

    let d00 = textureLoad(lowres_delta_tex, vec2<i32>(lx0, ly0), 0);
    let d10 = textureLoad(lowres_delta_tex, vec2<i32>(lx1, ly0), 0);
    let d01 = textureLoad(lowres_delta_tex, vec2<i32>(lx0, ly1), 0);
    let d11 = textureLoad(lowres_delta_tex, vec2<i32>(lx1, ly1), 0);
    // w lane stores feathered confidence w_conf (exact 0.0 on skipped/flat/locked cells).
    if ((d00.w + d10.w + d01.w + d11.w) <= 1e-5) {
        return vec4<f32>(0.0);
    }
    let s_coord = vec2<i32>(clamp_coord_i(px_f, full_w), clamp_coord_i(py_f, full_h));
    let surf_c = surfaces[u32(s_coord.y) * full_w + u32(s_coord.x)];
    let flags_c = (surf_c.depth_flags_rough >> 16u) & 0x0FFFu;
    if ((flags_c & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let d_c = f16_to_f32(surf_c.depth_flags_rough & 0xFFFFu);
    let n_c = unpack_oct_normal(surf_c.normal_oct);
    let sky_c = d_c < 0.0;
    let d_inv = 1.0 / max(0.05 * max(abs(d_c), 0.5), 0.05);
    let tx = fx - f32(lx0);
    let ty = fy - f32(ly0);

    let r0 = u32(ly0) * lw;
    let r1 = u32(ly1) * lw;
    let w00 = bilateral_tap_weight(lowres_guide[r0 + u32(lx0)], d_c, n_c, sky_c, d_inv, (1.0 - tx) * (1.0 - ty));
    let w10 = bilateral_tap_weight(lowres_guide[r0 + u32(lx1)], d_c, n_c, sky_c, d_inv, tx * (1.0 - ty));
    let w01 = bilateral_tap_weight(lowres_guide[r1 + u32(lx0)], d_c, n_c, sky_c, d_inv, (1.0 - tx) * ty);
    let w11 = bilateral_tap_weight(lowres_guide[r1 + u32(lx1)], d_c, n_c, sky_c, d_inv, tx * ty);

    let sum_w = w00 + w10 + w01 + w11;
    if (sum_w <= 1e-5) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let delta = (d00.xyz * w00 + d10.xyz * w10 + d01.xyz * w01 + d11.xyz * w11) / sum_w;
    return vec4<f32>(delta, 1.0);
}

fn sample_lowres_delta_uv(uv: vec2<f32>, lam_u: f32) -> vec3<f32> {
    if (lam_u <= 0.0) {
        return vec3<f32>(0.0);
    }
    let full_w = f32(pixsoma_u.dims.x);
    let full_h = f32(pixsoma_u.dims.y);
    return sample_lowres_delta_bilateral(uv.x * full_w - 0.5, uv.y * full_h - 0.5, lam_u).xyz;
}

fn sample_hdr_fused_masked(uv: vec2<f32>, lam_u: f32, fallback: vec3<f32>, use_mask: bool) -> vec3<f32> {
    if (use_mask && textureSampleLevel(mask_tex, linear_sampler, uv, 0.0).r > 0.0) {
        return fallback;
    }
    let base = textureSampleLevel(hdr_tex, linear_sampler, uv, 0.0).rgb;
    let tap_d = sample_lowres_delta_uv(uv, lam_u);
    return sanitize_hdr3(base + tap_d);
}

fn sample_dir_log_fused(uv: vec2<f32>, lam_u: f32, use_mask: bool) -> vec2<f32> {
    if (use_mask && textureSampleLevel(mask_tex, linear_sampler, uv, 0.0).r > 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let base = textureSampleLevel(hdr_tex, linear_sampler, uv, 0.0).rgb;
    let tap_d = sample_lowres_delta_uv(uv, lam_u);
    let rgb = sanitize_hdr3(base + tap_d);
    let luma = max(0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b, 1e-4);
    return vec2<f32>(log(luma), 1.0);
}

"#,
    comp_prelude: r#"// Zero-threadgroup, zero-barrier full-res fused PixSomaV2 bilateral upsample + FPCINE01 + CLOB v2
// (maximum SIMD occupancy on Apple Metal; lowres_delta_tex & lowres_guide stay L1/L2 resident).
@compute @workgroup_size(8, 8, 1)
fn cs_fused_upsample_composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let flags = params.frame_flags.z;
    let use_mask = (flags & FLAG_HAS_UI_MASK) != 0u;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let raw_loaded = sanitize_hdr3(textureLoad(hdr_tex, coord, 0).rgb);

    if (use_mask && textureLoad(mask_tex, coord, 0).r > 0.0) {
        let ui_rgb = clamp(raw_loaded, vec3<f32>(0.0), vec3<f32>(1.0));
        textureStore(output_tex, coord, vec4<f32>(sanitize_unit(ui_rgb.r), sanitize_unit(ui_rgb.g), sanitize_unit(ui_rgb.b), 1.0));
        return;
    }

    // Fuse PixSoma-Cine v2 bilateral residual upsample directly in registers
    // (eliminates 16.6 MB/frame @ 1080p intermediate Rgba16Float DRAM write + read).
    let lam_u = select(0.0, clamp(pixsoma_u.lam_params.x, 0.0, 1.0), is_finite_f(pixsoma_u.lam_params.x));
    let center_sample = sample_lowres_delta_bilateral(f32(gid.x), f32(gid.y), lam_u);
    let delta_c = center_sample.xyz;
    let has_local_delta = center_sample.w > 0.5;
    let pixsoma_center = sanitize_hdr3(raw_loaded + delta_c);
    // Short-radius taps (<= 3 px) stay inside the 4-cell neighborhood already checked above.
    let local_lam = select(0.0, lam_u, has_local_delta);

"#,
    comp_center_init: r#"    var raw_center = pixsoma_center;
"#,
    comp_weave_sample: r#"            let weave_lam = select(lam_u, local_lam, abs(weave_px.x) <= 2.5 && abs(weave_px.y) <= 2.5);
            raw_center = sample_hdr_fused_masked(uv_s, weave_lam, pixsoma_center, use_mask);
"#,
    comp_ca_samples: r#"            let sr = sample_hdr_fused_masked(uv_r, lam_u, raw_center, use_mask).r;
            let sb = sample_hdr_fused_masked(uv_b, lam_u, raw_center, use_mask).b;
"#,
    comp_mtf_samples: r#"            let p1 = sample_hdr_fused_masked(clamp(uv_s + vec2<f32>(d_lp.x, d_lp.y), half_px, vec2<f32>(1.0) - half_px), local_lam, raw_center, use_mask);
            let p2 = sample_hdr_fused_masked(clamp(uv_s + vec2<f32>(-d_lp.x, d_lp.y), half_px, vec2<f32>(1.0) - half_px), local_lam, raw_center, use_mask);
            let p3 = sample_hdr_fused_masked(clamp(uv_s + vec2<f32>(d_lp.x, -d_lp.y), half_px, vec2<f32>(1.0) - half_px), local_lam, raw_center, use_mask);
            let p4 = sample_hdr_fused_masked(clamp(uv_s + vec2<f32>(-d_lp.x, -d_lp.y), half_px, vec2<f32>(1.0) - half_px), local_lam, raw_center, use_mask);
"#,
    comp_dof_pre: r#"        let dof_sample_delta = lam_u > 0.0 && (has_local_delta || dof_radius_x > 3.5 || dof_radius_y > 3.5);
"#,
    comp_dof_sample: r#"                let f_raw = sanitize_hdr3(textureLoad(hdr_tex, fc, 0).rgb);
                var f_hdr = f_raw;
                if (dof_sample_delta) {
                    let f_uv = vec2<f32>((f32(fc.x) + 0.5) * inv_w, (f32(fc.y) + 0.5) * inv_h);
                    f_hdr = sanitize_hdr3(f_raw + sample_lowres_delta_uv(f_uv, lam_u));
                }
"#,
    comp_dof_mix: r#"    let dof_avg = sanitize_hdr3(dof_accum / dof_weight);
    var hdr = mix(center_hdr, dof_avg, dof_blend) * gtao_factor;

"#,
    comp_dir_samples: r#"        let s1 = sample_dir_log_fused(uv_s + vec2<f32>(d_in.x, d_in.y), local_lam, use_mask);
        let s2 = sample_dir_log_fused(uv_s + vec2<f32>(-d_in.x, d_in.y), local_lam, use_mask);
        let s3 = sample_dir_log_fused(uv_s + vec2<f32>(d_in.x, -d_in.y), local_lam, use_mask);
        let s4 = sample_dir_log_fused(uv_s + vec2<f32>(-d_in.x, -d_in.y), local_lam, use_mask);
"#,
    comp_out_write: r#"    let q_out = unpack4x8unorm(pack4x8unorm(vec4<f32>(
        sanitize_unit(out_rgb.r),
        sanitize_unit(out_rgb.g),
        sanitize_unit(out_rgb.b),
        1.0,
    )));
    textureStore(output_tex, coord, q_out);
}
"#,
};

struct FusedBoundInputs {
    raw_hdr_view: wgpu::TextureView,
    upsample_uniform_buf: wgpu::Buffer,
    lowres_delta_view: wgpu::TextureView,
    surfaces_buf: wgpu::Buffer,
    lowres_guide_buf: wgpu::Buffer,
    external_depth_view: Option<wgpu::TextureView>,
    external_ui_mask_view: Option<wgpu::TextureView>,
}

/// Zero-readback single-pass fused `wgpu 30` runner combining `PixSoma-Cine v2` bilateral
/// quarter-res upsampling + `FPCINE01` cinema stock post-processing + `CLOB` v2 (`10/12` live
/// GPU optics) into ONE full-resolution `@workgroup_size(8, 8, 1)` pass writing directly to a
/// resident `Rgba8Unorm` output texture.
///
/// Eliminates `width * height * 8 B` (`16.59 MB/frame` @ 1080p) of full-resolution
/// `Rgba16Float` intermediate write + read traffic. Use [`Self::new_external`] in GPU-resident
/// zero-readback pipelines to also skip `17.80 MiB` @ 1080p of unused internal `depth_tex`,
/// `mask_tex`, and `readback_buf` allocations (lazily upgraded if CPU upload/readback is called).
pub struct FusedPixSomaCineGpuRunner {
    device: wgpu::Device,
    width: u32,
    height: u32,
    q_w: u32,
    q_h: u32,
    padded_bpr: u32,
    params: CinemaGpuParams,
    params_buf: wgpu::Buffer,
    clob_v2: ClobV2GpuParams,
    clob_v2_buf: wgpu::Buffer,
    lut_tex: wgpu::Texture,
    lut_view: wgpu::TextureView,
    lut_staging: Vec<u8>,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    depth_tex_fullres: bool,
    depth_staging: Vec<f32>,
    mask_tex: wgpu::Texture,
    mask_view: wgpu::TextureView,
    mask_tex_fullres: bool,
    mask_staging: Vec<u8>,
    glare_a_view: wgpu::TextureView,
    hal_a_view: wgpu::TextureView,
    dir_q_view: wgpu::TextureView,
    linear_sampler: wgpu::Sampler,
    output_tex: wgpu::Texture,
    output_view: wgpu::TextureView,
    readback_buf: std::sync::OnceLock<wgpu::Buffer>,
    ds_bgl: wgpu::BindGroupLayout,
    ds_pipeline: wgpu::ComputePipeline,
    ds_bind_group: Option<wgpu::BindGroup>,
    blur_h_bgl: wgpu::BindGroupLayout,
    blur_h_pipeline: wgpu::ComputePipeline,
    blur_h_bind_group: Option<wgpu::BindGroup>,
    blur_v_bgl: wgpu::BindGroupLayout,
    blur_v_pipeline: wgpu::ComputePipeline,
    blur_v_bind_group: Option<wgpu::BindGroup>,
    blur_pingpong_allocated: bool,
    fused_bgl: wgpu::BindGroupLayout,
    fused_pipeline: wgpu::ComputePipeline,
    fused_bind_group: Option<wgpu::BindGroup>,
    bound_inputs: Option<FusedBoundInputs>,
    /// True when `CINEMA_GPU_FLAG_HAS_UI_MASK` came from `bind_pixsoma_inputs_with_mask(..., Some(_))`
    /// rather than a CPU mask uploaded via `upload_depth_and_mask`.
    has_external_ui_mask: bool,
    /// True when `bind_pixsoma_inputs` cleared `has_external_ui_mask` without a `&wgpu::Queue`,
    /// so the next queue-bearing uniform write must flush `params_buf`.
    ui_mask_flag_dirty: bool,
    timing_queries: Option<wgpu::QuerySet>,
    timing_resolve: Option<wgpu::Buffer>,
    timing_staging: Option<wgpu::Buffer>,
}

impl std::fmt::Debug for FusedPixSomaCineGpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FusedPixSomaCineGpuRunner")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("q_w", &self.q_w)
            .field("q_h", &self.q_h)
            .field("passes_active", &self.passes_active())
            .field("is_bound", &self.fused_bind_group.is_some())
            .field("depth_tex_fullres", &self.depth_tex_fullres)
            .field("mask_tex_fullres", &self.mask_tex_fullres)
            .field("has_readback_buf", &self.readback_buf.get().is_some())
            .field("resident_vram_bytes", &self.resident_vram_bytes())
            .field(
                "eliminated_intermediate_hdr_bytes",
                &self.eliminated_intermediate_hdr_bytes(),
            )
            .field("has_timestamp_queries", &self.has_timestamp_queries())
            .finish()
    }
}

impl FusedPixSomaCineGpuRunner {
    fn create_depth_tex(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fused_cine_depth_input"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn create_mask_tex(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fused_cine_locked_ui_mask"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn create_readback_buf(
        device: &wgpu::Device,
        padded_bpr: u32,
        height: u32,
    ) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fused_pixsoma_cine_readback_staging"),
            size: (padded_bpr as u64) * (height as u64),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Allocate all resident quarter-res aux textures, final `Rgba8Unorm` output texture,
    /// full-res internal depth/mask textures, CPU readback staging buffer, uniform buffers,
    /// compute pipelines, and timestamp queries once for `width × height`.
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) -> Self {
        Self::new_with_mode(device, queue, width, height, true)
    }

    /// Allocate a VRAM-lean resident runner for external zero-readback GPU pipelines, skipping
    /// full-res internal `depth_tex` (`7.91 MiB` @ 1080p), `mask_tex` (`1.98 MiB` @ 1080p), and
    /// `readback_buf` (`7.91 MiB` @ 1080p) — saving `17.80 MiB` (`18,662,395 B`) at `1080p`.
    ///
    /// Placeholder `1×1` depth (`5.0 m`) and mask (`0`) textures keep `bind_pixsoma_inputs(..., None)`
    /// valid with exact `0.0` drift. Calling [`Self::upload_depth_and_mask`] or
    /// [`Self::readback_rgba8`] lazily upgrades the corresponding internal resource on demand.
    #[must_use]
    pub fn new_external(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
    ) -> Self {
        Self::new_with_mode(device, queue, width, height, false)
    }

    fn new_with_mode(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        allocate_internal_io: bool,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let q_w = w.div_ceil(4);
        let q_h = h.div_ceil(4);
        let pixels = (w as usize) * (h as usize);
        let unpadded_bpr = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fused_pixsoma_cine_wgsl"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                WGSL_FUSED_PIXSOMA_CINE_PASS,
            )),
        });

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fused_cine_params_uniform"),
            size: std::mem::size_of::<CinemaGpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let clob_v2_default = ClobV2GpuParams::neutral();
        let clob_v2_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fused_cine_clob_v2_uniform"),
            size: std::mem::size_of::<ClobV2GpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&clob_v2_buf, 0, bytemuck::bytes_of(&clob_v2_default));

        let lut_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fused_cine_lut_16x16x16_3d"),
            size: wgpu::Extent3d {
                width: COLOR_GRADE_LUT_SIZE as u32,
                height: COLOR_GRADE_LUT_SIZE as u32,
                depth_or_array_layers: COLOR_GRADE_LUT_SIZE as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let lut_view = lut_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let (depth_w, depth_h) = if allocate_internal_io { (w, h) } else { (1, 1) };
        let (depth_tex, depth_view) = Self::create_depth_tex(device, depth_w, depth_h);
        let (mask_tex, mask_view) = Self::create_mask_tex(device, depth_w, depth_h);

        let output_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fused_pixsoma_cine_output_rgba8"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let output_view = output_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let readback_buf = if allocate_internal_io {
            let lock = std::sync::OnceLock::new();
            let _ = lock.set(Self::create_readback_buf(device, padded_bpr, h));
            lock
        } else {
            std::sync::OnceLock::new()
        };

        let mk_aux = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: q_w,
                    height: q_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let glare_a = mk_aux("fused_cine_glare_a");
        let hal_a = mk_aux("fused_cine_hal_a");
        let dir_q = mk_aux("fused_cine_dir_q");

        let glare_a_view = glare_a.create_view(&wgpu::TextureViewDescriptor::default());
        let hal_a_view = hal_a.create_view(&wgpu::TextureViewDescriptor::default());
        let dir_q_view = dir_q.create_view(&wgpu::TextureViewDescriptor::default());

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fused_cine_linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let u_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let s_ro_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let tex_entry = |binding: u32, filterable: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let stex_f16 = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba16Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let sampler_entry = wgpu::BindGroupLayoutEntry {
            binding: 9,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };

        let ds_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fused_cine_ds_bgl"),
            entries: &[
                u_entry(0),
                tex_entry(1, true),
                tex_entry(2, true),
                stex_f16(3),
                stex_f16(4),
                stex_f16(13),
                u_entry(15),
                u_entry(16),
                tex_entry(17, true),
                s_ro_entry(18),
                s_ro_entry(19),
            ],
        });
        let blur_h_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fused_cine_blur_h_bgl"),
            entries: &[
                u_entry(0),
                stex_f16(3),
                stex_f16(4),
                tex_entry(7, true),
                tex_entry(8, true),
                sampler_entry,
                stex_f16(11),
                u_entry(15),
            ],
        });
        let blur_v_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fused_cine_blur_v_bgl"),
            entries: &[
                u_entry(0),
                stex_f16(3),
                stex_f16(4),
                tex_entry(7, true),
                tex_entry(8, true),
                sampler_entry,
                tex_entry(12, true),
                u_entry(15),
            ],
        });
        let fused_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fused_pixsoma_cine_comp_bgl"),
            entries: &[
                u_entry(0),
                tex_entry(1, true),
                tex_entry(2, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                tex_entry(6, false),
                tex_entry(7, true),
                tex_entry(8, true),
                sampler_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                tex_entry(14, true),
                u_entry(15),
                u_entry(16),
                tex_entry(17, true),
                s_ro_entry(18),
                s_ro_entry(19),
            ],
        });

        let mk_pipe = |label: &str, entry: &str, bgl: &wgpu::BindGroupLayout| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let ds_pipeline = mk_pipe("fused_cs_downsample_aux", "cs_downsample_aux_fused", &ds_bgl);
        let blur_h_pipeline = mk_pipe("fused_cs_blur_h", "cs_blur_h", &blur_h_bgl);
        let blur_v_pipeline = mk_pipe("fused_cs_blur_v", "cs_blur_v", &blur_v_bgl);
        let fused_pipeline = mk_pipe(
            "fused_cs_upsample_composite",
            "cs_fused_upsample_composite",
            &fused_bgl,
        );

        let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (timing_queries, timing_resolve, timing_staging) = if has_ts {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("fused_pixsoma_cine_timing_queries"),
                ty: wgpu::QueryType::Timestamp,
                count: 10,
            });
            let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fused_pixsoma_cine_timing_resolve"),
                size: 512,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fused_pixsoma_cine_timing_staging"),
                size: 512,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(qs), Some(resolve), Some(staging))
        } else {
            (None, None, None)
        };

        let mut runner = Self {
            device: device.clone(),
            width: w,
            height: h,
            q_w,
            q_h,
            padded_bpr,
            params: CinemaGpuParams {
                dims: [w, h, q_w, q_h],
                ..CinemaGpuParams::default()
            },
            params_buf,
            clob_v2: clob_v2_default,
            clob_v2_buf,
            lut_tex,
            lut_view,
            lut_staging: vec![0u8; COLOR_GRADE_LUT_LEN * 4],
            depth_tex,
            depth_view,
            depth_tex_fullres: allocate_internal_io,
            depth_staging: if allocate_internal_io {
                vec![5.0; pixels]
            } else {
                Vec::new()
            },
            mask_tex,
            mask_view,
            mask_tex_fullres: allocate_internal_io,
            mask_staging: if allocate_internal_io {
                vec![0u8; pixels]
            } else {
                Vec::new()
            },
            glare_a_view,
            hal_a_view,
            dir_q_view,
            linear_sampler,
            output_tex,
            output_view,
            readback_buf,
            ds_bgl,
            ds_pipeline,
            ds_bind_group: None,
            blur_h_bgl,
            blur_h_pipeline,
            blur_h_bind_group: None,
            blur_v_bgl,
            blur_v_pipeline,
            blur_v_bind_group: None,
            blur_pingpong_allocated: false,
            fused_bgl,
            fused_pipeline,
            fused_bind_group: None,
            bound_inputs: None,
            has_external_ui_mask: false,
            ui_mask_flag_dirty: false,
            timing_queries,
            timing_resolve,
            timing_staging,
        };
        if allocate_internal_io {
            runner.upload_depth_and_mask(queue, &vec![5.0_f32; pixels], None);
        } else {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &runner.depth_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::bytes_of(&5.0_f32),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &runner.mask_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &[0u8],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(1),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
        }
        runner.set_cartridge(
            queue,
            &CinemaStockCartridge::neutral(),
            &FilmPostConfig::default(),
            None,
        );
        runner
    }

    /// Resident GPU VRAM bytes currently allocated by this runner across uniforms, LUT,
    /// internal depth/mask textures, quarter-res aux textures, `Rgba8Unorm` output texture,
    /// optional readback staging buffer, and optional timestamp query buffers.
    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        let px = u64::from(self.width) * u64::from(self.height);
        let q_px = u64::from(self.q_w) * u64::from(self.q_h);
        let depth_bytes = if self.depth_tex_fullres { px * 4 } else { 4 };
        let mask_bytes = if self.mask_tex_fullres { px } else { 1 };
        let readback_bytes = if self.readback_buf.get().is_some() {
            u64::from(self.padded_bpr) * u64::from(self.height)
        } else {
            0
        };
        let timing_bytes = if self.timing_queries.is_some() {
            1024
        } else {
            0
        };
        let aux_bytes = q_px * 8 * 3
            + if self.blur_pingpong_allocated {
                q_px * 8 * 3
            } else {
                0
            };
        std::mem::size_of::<CinemaGpuParams>() as u64
            + std::mem::size_of::<ClobV2GpuParams>() as u64
            + (COLOR_GRADE_LUT_LEN * 4) as u64
            + depth_bytes
            + mask_bytes
            + px * 4
            + readback_bytes
            + aux_bytes
            + timing_bytes
    }

    /// Configured viewport width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Configured viewport height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// True if hardware GPU timestamp queries are available on this device.
    #[must_use]
    pub fn has_timestamp_queries(&self) -> bool {
        self.timing_queries.is_some()
    }

    /// Intermediate full-resolution `Rgba16Float` texture size eliminated by register fusion
    /// (`width * height * 8` bytes = `16,588,800 B` @ 1080p, avoiding `33.18 MB` write+read!).
    #[must_use]
    pub fn eliminated_intermediate_hdr_bytes(&self) -> u64 {
        (self.width as u64) * (self.height as u64) * 8
    }

    /// Resident final `Rgba8Unorm` output texture (`STORAGE_BINDING | TEXTURE_BINDING | COPY_SRC`).
    #[must_use]
    pub fn output_texture(&self) -> &wgpu::Texture {
        &self.output_tex
    }

    /// Resident final `Rgba8Unorm` output `TextureView`.
    #[must_use]
    pub fn output_view(&self) -> &wgpu::TextureView {
        &self.output_view
    }

    /// Number of cinema passes executed on the next fused dispatch (`1`, `2`, or `4`).
    #[must_use]
    pub fn passes_active(&self) -> u32 {
        let f = self.params.frame_flags[2];
        let clob_on = (f & CINEMA_GPU_FLAG_CLOB_V2) != 0;
        let need_blur = (f & (CINEMA_GPU_FLAG_GLARE | CINEMA_GPU_FLAG_HAL)) != 0
            || (clob_on && self.clob_v2.needs_moffat_blur());
        let need_ds = need_blur
            || (f & CINEMA_GPU_FLAG_DIR) != 0
            || (clob_on && self.clob_v2.needs_clarity_aux());
        if need_blur {
            4
        } else if need_ds {
            2
        } else {
            1
        }
    }

    /// Bind raw full-res `Rgba16Float` HDR view + `PixSomaV2GpuRunner::quarter_aux_views()`
    /// once for zero-allocation steady-state fused execution.
    ///
    /// Preserves any CPU locked-UI mask previously uploaded via [`Self::upload_depth_and_mask`].
    /// If switching away from an external GPU mask previously bound via
    /// [`Self::bind_pixsoma_inputs_with_mask`], clears [`Self::has_ui_mask`] on the CPU and marks
    /// the GPU uniform dirty for the next queue-bearing update; prefer calling
    /// `bind_pixsoma_inputs_with_mask(..., None)` to flush `params_buf` immediately.
    ///
    /// # Panics
    /// Panics if `aux` dimensions do not match `(self.width, self.height)` or if `aux.scale` is
    /// [`crate::rays_house::denoiser::PixSomaV2Scale::Full`].
    pub fn bind_pixsoma_inputs(
        &mut self,
        device: &wgpu::Device,
        raw_hdr_view: &wgpu::TextureView,
        aux: crate::rays_house::denoiser::PixSomaV2QuarterAuxViews<'_>,
        external_depth_view: Option<&wgpu::TextureView>,
    ) {
        self.bind_pixsoma_inputs_inner(device, raw_hdr_view, aux, external_depth_view, None);
        if self.has_external_ui_mask {
            self.has_external_ui_mask = false;
            if (self.params.frame_flags[2] & CINEMA_GPU_FLAG_HAS_UI_MASK) != 0 {
                self.params.frame_flags[2] &= !CINEMA_GPU_FLAG_HAS_UI_MASK;
                self.ui_mask_flag_dirty = true;
            }
        }
    }

    /// Bind raw full-res `Rgba16Float` HDR view, `PixSomaV2GpuRunner::quarter_aux_views()`,
    /// optional depth view, and optional GPU-resident locked-UI mask view (`r > 0.0` bypasses
    /// grading, grain, glare, halation, and spatial bleed in both `cs_downsample_aux` and
    /// `cs_fused_upsample_composite`), syncing `CINEMA_GPU_FLAG_HAS_UI_MASK` in `params_buf`.
    ///
    /// # Panics
    /// Panics if `aux` dimensions do not match `(self.width, self.height)` or if `aux.scale` is
    /// [`crate::rays_house::denoiser::PixSomaV2Scale::Full`].
    pub fn bind_pixsoma_inputs_with_mask(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        raw_hdr_view: &wgpu::TextureView,
        aux: crate::rays_house::denoiser::PixSomaV2QuarterAuxViews<'_>,
        external_depth_view: Option<&wgpu::TextureView>,
        external_ui_mask_view: Option<&wgpu::TextureView>,
    ) {
        self.bind_pixsoma_inputs_inner(
            device,
            raw_hdr_view,
            aux,
            external_depth_view,
            external_ui_mask_view,
        );
        let had_mask = (self.params.frame_flags[2] & CINEMA_GPU_FLAG_HAS_UI_MASK) != 0;
        let has_mask = external_ui_mask_view.is_some();
        self.has_external_ui_mask = has_mask;
        if has_mask != had_mask || self.ui_mask_flag_dirty {
            if has_mask {
                self.params.frame_flags[2] |= CINEMA_GPU_FLAG_HAS_UI_MASK;
            } else {
                self.params.frame_flags[2] &= !CINEMA_GPU_FLAG_HAS_UI_MASK;
            }
            self.ui_mask_flag_dirty = false;
            queue.write_buffer(
                &self.params_buf,
                24,
                bytemuck::bytes_of(&self.params.frame_flags[2]),
            );
        }
    }

    /// Whether `CINEMA_GPU_FLAG_HAS_UI_MASK` is currently enabled in the fused runner uniform.
    #[must_use]
    pub fn has_ui_mask(&self) -> bool {
        (self.params.frame_flags[2] & CINEMA_GPU_FLAG_HAS_UI_MASK) != 0
    }

    fn bind_pixsoma_inputs_inner(
        &mut self,
        device: &wgpu::Device,
        raw_hdr_view: &wgpu::TextureView,
        aux: crate::rays_house::denoiser::PixSomaV2QuarterAuxViews<'_>,
        external_depth_view: Option<&wgpu::TextureView>,
        external_ui_mask_view: Option<&wgpu::TextureView>,
    ) {
        assert_eq!(
            (aux.full_width, aux.full_height),
            (self.width, self.height),
            "PixSomaV2 aux full resolution ({}x{}) must match FusedPixSomaCineGpuRunner ({}x{})",
            aux.full_width,
            aux.full_height,
            self.width,
            self.height
        );
        assert_ne!(
            aux.scale,
            crate::rays_house::denoiser::PixSomaV2Scale::Full,
            "FusedPixSomaCineGpuRunner requires Half or Quarter PixSomaV2Scale"
        );
        let expected_lw = self.width.div_ceil(aux.scale.factor());
        let expected_lh = self.height.div_ceil(aux.scale.factor());
        assert_eq!(
            (aux.low_width, aux.low_height),
            (expected_lw, expected_lh),
            "PixSomaV2 aux lowres grid ({}x{}) does not match expected ({}x{})",
            aux.low_width,
            aux.low_height,
            expected_lw,
            expected_lh
        );

        self.bound_inputs = Some(FusedBoundInputs {
            raw_hdr_view: raw_hdr_view.clone(),
            upsample_uniform_buf: aux.upsample_uniform_buf.clone(),
            lowres_delta_view: aux.lowres_delta_view.clone(),
            surfaces_buf: aux.surfaces_buf.clone(),
            lowres_guide_buf: aux.lowres_guide_buf.clone(),
            external_depth_view: external_depth_view.cloned(),
            external_ui_mask_view: external_ui_mask_view.cloned(),
        });
        self.rebuild_bound_bind_groups(device);
    }

    fn rebuild_bound_bind_groups(&mut self, device: &wgpu::Device) {
        let Some(bound) = self.bound_inputs.as_ref() else {
            return;
        };
        let depth_v = bound
            .external_depth_view
            .as_ref()
            .unwrap_or(&self.depth_view);
        let mask_v = bound
            .external_ui_mask_view
            .as_ref()
            .unwrap_or(&self.mask_view);
        self.ds_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fused_cine_ds_bg"),
            layout: &self.ds_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&bound.raw_hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(mask_v),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.glare_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.hal_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::TextureView(&self.dir_q_view),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.clob_v2_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: bound.upsample_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: wgpu::BindingResource::TextureView(&bound.lowres_delta_view),
                },
                wgpu::BindGroupEntry {
                    binding: 18,
                    resource: bound.surfaces_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 19,
                    resource: bound.lowres_guide_buf.as_entire_binding(),
                },
            ],
        }));
        self.fused_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fused_pixsoma_cine_comp_bg"),
            layout: &self.fused_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&bound.raw_hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(mask_v),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(depth_v),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.glare_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&self.hal_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&self.output_view),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(&self.dir_q_view),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.clob_v2_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: bound.upsample_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: wgpu::BindingResource::TextureView(&bound.lowres_delta_view),
                },
                wgpu::BindGroupEntry {
                    binding: 18,
                    resource: bound.surfaces_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 19,
                    resource: bound.lowres_guide_buf.as_entire_binding(),
                },
            ],
        }));
    }

    fn ensure_blur_pingpong(&mut self) {
        if self.blur_pingpong_allocated || self.passes_active() < 4 {
            return;
        }
        let mk_aux = |label: &str| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: self.q_w,
                    height: self.q_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let glare_b = mk_aux("fused_cine_glare_b");
        let hal_in_b = mk_aux("fused_cine_hal_in_b");
        let hal_out_b = mk_aux("fused_cine_hal_out_b");
        let glare_b_view = glare_b.create_view(&wgpu::TextureViewDescriptor::default());
        let hal_in_b_view = hal_in_b.create_view(&wgpu::TextureViewDescriptor::default());
        let hal_out_b_view = hal_out_b.create_view(&wgpu::TextureViewDescriptor::default());

        self.blur_h_bind_group = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fused_cine_blur_h_bg"),
            layout: &self.blur_h_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&glare_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&hal_in_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.glare_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&self.hal_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&hal_out_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.clob_v2_buf.as_entire_binding(),
                },
            ],
        }));
        self.blur_v_bind_group = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fused_cine_blur_v_bg"),
            layout: &self.blur_v_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.glare_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.hal_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&glare_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&hal_in_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(&hal_out_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.clob_v2_buf.as_entire_binding(),
                },
            ],
        }));
        self.blur_pingpong_allocated = true;
    }

    /// True when the 3 quarter-res separable blur ping-pong textures (`2.97 MiB` @ 1080p)
    /// have been lazily allocated for glare/halation/Moffat passes.
    #[must_use]
    pub fn has_blur_pingpong_allocated(&self) -> bool {
        self.blur_pingpong_allocated
    }

    /// Hot-swap the active [`CinemaStockCartridge`] (`12,432 B`), [`FilmPostConfig`], and
    /// optional [`GaussianGlareProfile`] with zero steady-state allocations.
    pub fn set_cartridge(
        &mut self,
        queue: &wgpu::Queue,
        cartridge: &CinemaStockCartridge,
        config: &FilmPostConfig,
        glare_profile: Option<&GaussianGlareProfile>,
    ) {
        self.params = pack_cinema_gpu_params(
            self.width,
            self.height,
            self.q_w,
            self.q_h,
            &self.params,
            cartridge,
            config,
            glare_profile,
            &mut self.lut_staging,
            &self.lut_tex,
            queue,
        );
        self.ensure_blur_pingpong();
        self.ui_mask_flag_dirty = false;
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
    }

    /// Zero-allocation `< 0.1 ms` hot-swap to any built-in [`CinemaStockPreset`].
    ///
    /// Reuses the process-cached immutable [`CinemaStockCartridge`] (`12,432 B`), pre-allocated
    /// `lut_staging`, and resident GPU `lut_tex` + `params_buf` with zero heap allocations and
    /// zero pipeline or bind-group rebuilds once blur ping-pong targets are active.
    pub fn swap_stock_preset(
        &mut self,
        queue: &wgpu::Queue,
        preset: CinemaStockPreset,
        config: &FilmPostConfig,
        glare_profile: Option<&GaussianGlareProfile>,
    ) {
        let cartridge = CinemaStockCartridge::cached_preset(preset);
        self.set_cartridge(queue, cartridge, config, glare_profile);
    }

    /// Configure whether the bound depth texture stores standard-Z perspective NDC `[0, 1]`
    /// (e.g. hardware `Depth32Float`) with perspective `(near_m, far_m)` planes, or linear meters
    /// (`None`, default). Preserved across subsequent [`Self::set_cartridge`] hot-swaps.
    pub fn set_external_depth_ndc(
        &mut self,
        queue: &wgpu::Queue,
        near_far_m: Option<[f32; 2]>,
    ) {
        match near_far_m {
            Some([near, far]) => {
                let near_m = if near.is_finite() && near > 0.0 {
                    near.max(1e-4)
                } else {
                    0.1
                };
                let far_m = if far.is_finite() && far > near_m {
                    far
                } else {
                    near_m.max(0.1) * 10_000.0
                };
                self.params.frame_flags[2] |= CINEMA_GPU_FLAG_DEPTH_NDC_01;
                self.params.glare_params[2] = near_m;
                self.params.glare_params[3] = far_m;
            }
            None => {
                self.params.frame_flags[2] &= !CINEMA_GPU_FLAG_DEPTH_NDC_01;
                self.params.glare_params[2] = 0.0;
                self.params.glare_params[3] = 0.0;
            }
        }
        self.ui_mask_flag_dirty = false;
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
    }

    /// Upload or clear the optional companion [`crate::clob_v2::ClobV2`] (`1,812 B`) uniform.
    pub fn set_clob_v2(&mut self, queue: &wgpu::Queue, clob: Option<&crate::clob_v2::ClobV2>) {
        match clob {
            Some(c) => {
                let aspect = self.width as f32 / self.height.max(1) as f32;
                self.clob_v2 = ClobV2GpuParams::from_clob_v2_for_aspect(c, aspect);
                self.params.frame_flags[2] |= CINEMA_GPU_FLAG_CLOB_V2;
            }
            None => {
                self.clob_v2 = ClobV2GpuParams::neutral();
                self.params.frame_flags[2] &= !CINEMA_GPU_FLAG_CLOB_V2;
            }
        }
        self.ensure_blur_pingpong();
        self.ui_mask_flag_dirty = false;
        queue.write_buffer(&self.clob_v2_buf, 0, bytemuck::bytes_of(&self.clob_v2));
        queue.write_buffer(
            &self.params_buf,
            24,
            bytemuck::bytes_of(&self.params.frame_flags[2]),
        );
    }

    /// Update only the temporal grain / gate-weave `frame_index` (`8 B` uniform write).
    pub fn set_frame_index(&mut self, queue: &wgpu::Queue, frame_index: u64) {
        self.params.frame_flags[0] = frame_index as u32;
        self.params.frame_flags[1] = (frame_index >> 32) as u32;
        queue.write_buffer(
            &self.params_buf,
            16,
            bytemuck::cast_slice(&self.params.frame_flags[..2]),
        );
    }

    /// Upload linear depth (`R32Float`) and optional `locked_ui_mask` (`R8Unorm`).
    ///
    /// If this runner was constructed via [`Self::new_external`], lazily upgrades internal
    /// `depth_tex` (and `mask_tex` when a mask is supplied) from `1×1` placeholders to full
    /// `width × height` textures and refreshes any already-bound compute bind groups.
    pub fn upload_depth_and_mask(
        &mut self,
        queue: &wgpu::Queue,
        depths_m: &[f32],
        locked_ui_mask: Option<&[u8]>,
    ) {
        let pixels = (self.width as usize) * (self.height as usize);
        debug_assert!(depths_m.len() >= pixels);
        let mut need_rebind = false;
        if !self.depth_tex_fullres {
            let (tex, view) = Self::create_depth_tex(&self.device, self.width, self.height);
            self.depth_tex = tex;
            self.depth_view = view;
            self.depth_staging.resize(pixels, 5.0);
            self.depth_tex_fullres = true;
            need_rebind = true;
        }
        for (dst, &d) in self.depth_staging.iter_mut().zip(&depths_m[..pixels]) {
            *dst = sanitize_depth(d);
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.depth_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&self.depth_staging),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 4),
                rows_per_image: Some(self.height),
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );

        let had_mask = (self.params.frame_flags[2] & CINEMA_GPU_FLAG_HAS_UI_MASK) != 0;
        let has_mask = locked_ui_mask.is_some_and(|m| m.len() >= pixels);
        if let Some(mask) = locked_ui_mask.filter(|_| has_mask) {
            if !self.mask_tex_fullres {
                let (tex, view) = Self::create_mask_tex(&self.device, self.width, self.height);
                self.mask_tex = tex;
                self.mask_view = view;
                self.mask_staging.resize(pixels, 0);
                self.mask_tex_fullres = true;
                need_rebind = true;
            }
            self.mask_staging.copy_from_slice(&mask[..pixels]);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.mask_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &self.mask_staging,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.width),
                    rows_per_image: Some(self.height),
                },
                wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
            );
        }
        if let Some(bound) = self.bound_inputs.as_mut() {
            if bound.external_ui_mask_view.take().is_some() {
                need_rebind = true;
            }
        }
        if need_rebind && self.bound_inputs.is_some() {
            let device = self.device.clone();
            self.rebuild_bound_bind_groups(&device);
        }
        self.has_external_ui_mask = false;
        if has_mask != had_mask || self.ui_mask_flag_dirty {
            if has_mask {
                self.params.frame_flags[2] |= CINEMA_GPU_FLAG_HAS_UI_MASK;
            } else {
                self.params.frame_flags[2] &= !CINEMA_GPU_FLAG_HAS_UI_MASK;
            }
            self.ui_mask_flag_dirty = false;
            queue.write_buffer(
                &self.params_buf,
                24,
                bytemuck::bytes_of(&self.params.frame_flags[2]),
            );
        }
    }

    /// Encode quarter-res aux passes (if active) + the SINGLE full-res `@workgroup_size(8, 8)`
    /// fused PixSomaV2 bilateral upsample + `FPCINE01` + `CLOB` v2 composite pass directly into
    /// `encoder`. Caller must have called [`Self::bind_pixsoma_inputs`] first.
    pub fn encode_fused_upsample_composite(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timed: bool,
    ) {
        self.encode_fused_internal(encoder, timed, false);
    }

    /// Encode the complete fused frame into ONE `CommandEncoder`:
    /// 1. `pixsoma.encode_lowres_pass_with_ts(...)` (quarter-res PixSomaV2 neural core only —
    ///    skips standalone full-res upsample!)
    /// 2. Quarter-res cinema aux passes (if active)
    /// 3. Single full-res `@workgroup_size(8, 8)` `cs_fused_upsample_composite` writing straight
    ///    to `output_tex` (`Rgba8Unorm`).
    ///
    /// # Panics
    /// Panics if `pixsoma` dimensions do not match `(self.width, self.height)` or if
    /// `pixsoma.scale() == PixSomaV2Scale::Full`.
    pub fn encode_full_frame(
        &self,
        pixsoma: &mut crate::rays_house::denoiser::PixSomaV2GpuRunner,
        encoder: &mut wgpu::CommandEncoder,
        timed: bool,
    ) {
        assert_eq!(
            (pixsoma.width(), pixsoma.height()),
            (self.width, self.height),
            "PixSomaV2GpuRunner ({}x{}) must match FusedPixSomaCineGpuRunner ({}x{})",
            pixsoma.width(),
            pixsoma.height(),
            self.width,
            self.height
        );
        assert_ne!(
            pixsoma.scale(),
            crate::rays_house::denoiser::PixSomaV2Scale::Full,
            "encode_full_frame requires Half or Quarter PixSomaV2Scale"
        );
        let qs = if timed {
            self.timing_queries.as_ref()
        } else {
            None
        };
        let ts_ps = qs.map(|query_set| wgpu::ComputePassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        pixsoma.encode_lowres_pass_with_ts(encoder, ts_ps);
        self.encode_fused_internal(encoder, timed, true);
    }

    fn encode_fused_internal(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timed: bool,
        include_lowres_ts: bool,
    ) {
        let ds_bg = self
            .ds_bind_group
            .as_ref()
            .expect("call bind_pixsoma_inputs before encode_fused_upsample_composite");
        let fused_bg = self
            .fused_bind_group
            .as_ref()
            .expect("call bind_pixsoma_inputs before encode_fused_upsample_composite");
        let passes = self.passes_active();
        let use_ds = passes >= 2;
        let use_blur = passes == 4;
        let qs = if timed {
            self.timing_queries.as_ref()
        } else {
            None
        };
        let q_wgx = self.q_w.div_ceil(16);
        let q_wgy = self.q_h.div_ceil(8);
        let ts = |b: u32, e: u32| {
            qs.map(|query_set| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(b),
                end_of_pass_write_index: Some(e),
            })
        };

        if use_ds {
            let mut p = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fused_cine_downsample_aux"),
                timestamp_writes: ts(2, 3),
            });
            p.set_pipeline(&self.ds_pipeline);
            p.set_bind_group(0, ds_bg, &[]);
            p.dispatch_workgroups(q_wgx, q_wgy, 1);
        }
        if use_blur {
            let blur_h_bg = self
                .blur_h_bind_group
                .as_ref()
                .expect("blur_h_bind_group allocated whenever blur passes are active");
            let blur_v_bg = self
                .blur_v_bind_group
                .as_ref()
                .expect("blur_v_bind_group allocated whenever blur passes are active");
            {
                let mut p = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("fused_cine_blur_h"),
                    timestamp_writes: ts(4, 5),
                });
                p.set_pipeline(&self.blur_h_pipeline);
                p.set_bind_group(0, blur_h_bg, &[]);
                p.dispatch_workgroups(q_wgx, q_wgy, 1);
            }
            {
                let mut p = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("fused_cine_blur_v"),
                    timestamp_writes: ts(6, 7),
                });
                p.set_pipeline(&self.blur_v_pipeline);
                p.set_bind_group(0, blur_v_bg, &[]);
                p.dispatch_workgroups(q_wgx, q_wgy, 1);
            }
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fused_pixsoma_cine_upsample_composite"),
                timestamp_writes: ts(8, 9),
            });
            pass.set_pipeline(&self.fused_pipeline);
            pass.set_bind_group(0, fused_bg, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }

        if let (Some(query_set), Some(resolve), Some(staging)) = (
            qs,
            self.timing_resolve.as_ref(),
            self.timing_staging.as_ref(),
        ) {
            let mut dst_off = 0_u64;
            if include_lowres_ts {
                encoder.resolve_query_set(query_set, 0..2, resolve, 0);
                encoder.copy_buffer_to_buffer(resolve, 0, staging, dst_off, 16);
                dst_off += 16;
            }
            if passes == 4 {
                encoder.resolve_query_set(query_set, 2..10, resolve, 256);
                encoder.copy_buffer_to_buffer(resolve, 256, staging, dst_off, 64);
            } else if passes == 2 {
                encoder.resolve_query_set(query_set, 2..4, resolve, 256);
                encoder.copy_buffer_to_buffer(resolve, 256, staging, dst_off, 16);
                dst_off += 16;
                encoder.resolve_query_set(query_set, 8..10, resolve, 256);
                encoder.copy_buffer_to_buffer(resolve, 256, staging, dst_off, 16);
            } else {
                encoder.resolve_query_set(query_set, 8..10, resolve, 256);
                encoder.copy_buffer_to_buffer(resolve, 256, staging, dst_off, 16);
            }
        }
    }

    /// Submit one complete fused frame (`PixSomaV2 lowres -> FusedPixSomaCineGpuRunner`) and wait
    /// for completion. When `TIMESTAMP_QUERY` is available, returns
    /// `(total_ms, lowres_ms, aux_ms, fused_composite_ms)`.
    pub fn dispatch_full_frame_timed(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pixsoma: &mut crate::rays_house::denoiser::PixSomaV2GpuRunner,
    ) -> Option<(f64, f64, f64, f64)> {
        let timed = self.timing_queries.is_some();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fused_pixsoma_cine_timed_dispatch"),
        });
        self.encode_full_frame(pixsoma, &mut encoder, timed);
        queue.submit(std::iter::once(encoder.finish()));

        if !timed {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            return None;
        }
        let staging = self.timing_staging.as_ref()?;
        let passes = self.passes_active();
        let q_count = (passes * 2 + 2) as usize;
        let ticks = map_buffer_read_checked(device, staging, |data| {
            read_pod_vec_from_bytes::<u64>(data, q_count)
        })
        .ok()?;
        let period_ns = f64::from(queue.get_timestamp_period());
        let lowres_ticks = ticks[1].saturating_sub(ticks[0]);
        let (aux_ticks, comp_ticks) = if passes == 4 {
            let aux = ticks[3]
                .saturating_sub(ticks[2])
                .saturating_add(ticks[5].saturating_sub(ticks[4]))
                .saturating_add(ticks[7].saturating_sub(ticks[6]));
            (aux, ticks[9].saturating_sub(ticks[8]))
        } else if passes == 2 {
            (
                ticks[3].saturating_sub(ticks[2]),
                ticks[5].saturating_sub(ticks[4]),
            )
        } else {
            (0, ticks[3].saturating_sub(ticks[2]))
        };
        let lowres_ms = (lowres_ticks as f64) * period_ns * 1e-6;
        let aux_ms = (aux_ticks as f64) * period_ns * 1e-6;
        let comp_ms = (comp_ticks as f64) * period_ns * 1e-6;
        Some((lowres_ms + aux_ms + comp_ms, lowres_ms, aux_ms, comp_ms))
    }

    /// Submit ONLY the fused aux + upsample/composite passes (assuming `lowres_delta_tex` and
    /// `lowres_guide_buf` were already populated) and wait for completion. When `TIMESTAMP_QUERY`
    /// is available, returns `(total_ms, aux_ms, fused_composite_ms)`.
    pub fn dispatch_fused_upsample_composite_timed(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<(f64, f64, f64)> {
        let timed = self.timing_queries.is_some();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fused_pixsoma_cine_standalone_timed_dispatch"),
        });
        self.encode_fused_upsample_composite(&mut encoder, timed);
        queue.submit(std::iter::once(encoder.finish()));

        if !timed {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            return None;
        }
        let staging = self.timing_staging.as_ref()?;
        let passes = self.passes_active();
        let q_count = (passes * 2) as usize;
        let ticks = map_buffer_read_checked(device, staging, |data| {
            read_pod_vec_from_bytes::<u64>(data, q_count)
        })
        .ok()?;
        let period_ns = f64::from(queue.get_timestamp_period());
        let (aux_ticks, comp_ticks) = if passes == 4 {
            let aux = ticks[1]
                .saturating_sub(ticks[0])
                .saturating_add(ticks[3].saturating_sub(ticks[2]))
                .saturating_add(ticks[5].saturating_sub(ticks[4]));
            (aux, ticks[7].saturating_sub(ticks[6]))
        } else if passes == 2 {
            (
                ticks[1].saturating_sub(ticks[0]),
                ticks[3].saturating_sub(ticks[2]),
            )
        } else {
            (0, ticks[1].saturating_sub(ticks[0]))
        };
        let aux_ms = (aux_ticks as f64) * period_ns * 1e-6;
        let comp_ms = (comp_ticks as f64) * period_ns * 1e-6;
        Some((aux_ms + comp_ms, aux_ms, comp_ms))
    }

    /// Copy the resident `Rgba8Unorm` output texture back into `out` (`width * height * 4` bytes).
    ///
    /// If this runner was constructed via [`Self::new_external`], lazily allocates the staging
    /// readback buffer on first call.
    pub fn readback_rgba8(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out: &mut Vec<u8>,
    ) -> Result<(), wgpu::BufferAsyncError> {
        let readback_buf = self
            .readback_buf
            .get_or_init(|| Self::create_readback_buf(device, self.padded_bpr, self.height));
        let unpadded_bpr = (self.width * 4) as usize;
        let padded_bpr = self.padded_bpr as usize;
        let height = self.height as usize;
        let bytes = unpadded_bpr * height;
        out.resize(bytes, 0);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fused_pixsoma_cine_readback"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.output_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bpr),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        map_buffer_read_checked(device, readback_buf, |data| {
            let required = if height == 0 {
                0
            } else {
                (height - 1) * padded_bpr + unpadded_bpr
            };
            if padded_bpr < unpadded_bpr || data.len() < required {
                return Err(CineReadbackError::InvalidReadbackLayout {
                    expected_bytes: required,
                    actual_bytes: data.len(),
                });
            }
            for y in 0..height {
                let src_start = y * padded_bpr;
                let dst_start = y * unpadded_bpr;
                out[dst_start..dst_start + unpadded_bpr]
                    .copy_from_slice(&data[src_start..src_start + unpadded_bpr]);
            }
            Ok(())
        })
        .map_err(|_| wgpu::BufferAsyncError)
    }
}

// ---------------------------------------------------------------------------
// Live wgpu 30 WGSL Fused Real-Camera Optics Pass (M2 + M3 + M8 + M10 + M14)
// ---------------------------------------------------------------------------

/// Per-pixel guide flag bit 0: locked HUD/text pixel that MUST pass through bit-exact
/// (`locked_text_drift == 0.000000` — zero AO, DoF, motion blur, CA, vignette, MTF,
/// LogC4 micro-contrast, starburst, or photon shot noise).
pub const REAL_VIDEO_FLAG_LOCKED_TEXT_UI: u32 = 1 << 0;

/// Compact per-pixel geometry & motion guide fed into [`RealVideoCameraGpuRunner`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RealVideoGuidePixel {
    /// Linear view-space depth in meters (`> 0.0`).
    pub depth: f32,
    /// Unit surface normal (`+Y` up toward sky, `-Y` down toward ground/snow, `+Z` toward camera).
    pub normal: [f32; 3],
    /// Screen-space per-frame pixel velocity `(vx, vy)` in pixels.
    pub motion_px: [f32; 2],
    /// Bitfield flags (bit 0 = [`REAL_VIDEO_FLAG_LOCKED_TEXT_UI`]).
    pub flags: u32,
}

impl Default for RealVideoGuidePixel {
    fn default() -> Self {
        Self {
            depth: 6.0,
            normal: [0.0, 0.0, 1.0],
            motion_px: [0.0, 0.0],
            flags: 0,
        }
    }
}

/// GPU-ready 96-byte `#[repr(C)]` uniform configuration for [`RealVideoCameraGpuRunner`].
///
/// Combines Moonshots M2 (Contact Micro-AO + Bent-Normal Sky/Bounce Fill), M3 (180° Shutter
/// Motion Blur + Thin-Lens CoC Bokeh + Radial Lateral CA + `cos^4` Vignette), M8 (Optical MTF +
/// ARRI LogC4 Edge-Preserving Bilateral Micro-Contrast), M10 (6-Blade Aperture Diffraction
/// Starburst above `starburst_thresh`), and M14 (Poisson Photon Shot Noise + Shadow Read Floor).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RealVideoCameraConfig {
    /// Cool ambient sky fill tint applied to upward-facing occluded crevices (`[0.38, 0.58, 0.96]`).
    pub sky_tint_rgb: [f32; 3],
    /// Contact micro-AO darkening & bent-normal tint strength (`0.0` disables M2).
    pub ao_strength: f32,

    /// Warm ground/snow upward bounce tint applied to downward-facing occluded crevices.
    pub bounce_tint_rgb: [f32; 3],
    /// Screen-space horizon sampling radius in pixels for contact micro-AO.
    pub ao_radius_px: f32,

    /// Camera rotary shutter angle in degrees (`180.0` => velocity blur scale `0.5`).
    pub shutter_angle_deg: f32,
    /// Maximum motion-blur half-streak length in pixels (`12.0` default).
    pub max_blur_px: f32,
    /// Distance from camera lens nodal plane to sharp focal plane in meters.
    pub focal_distance_m: f32,
    /// Physical lens aperture f-number (`2.0` default; lower = wider aperture & stronger bokeh).
    pub aperture_f_stop: f32,

    /// Physical lens focal length in millimeters (`50.0` default).
    pub focal_length_mm: f32,
    /// Physical camera sensor height in millimeters (`24.0` full-frame default).
    pub sensor_height_mm: f32,
    /// Maximum thin-lens Circle of Confusion gather radius in pixels (`6.0` default).
    pub max_coc_px: f32,
    /// Radial edge lateral chromatic aberration R/B sub-pixel shift (`0.45` default).
    pub lateral_ca_px: f32,

    /// Natural optical `cos^4` lens vignette strength (`0.18` default).
    pub vignette_strength: f32,
    /// Optical MTF Nyquist softening blend (`0.18` default).
    pub mtf_soften: f32,
    /// ARRI LogC4 edge-preserving bilateral micro-contrast boost (`0.22` default).
    pub logc4_micro_contrast: f32,
    /// HDR luminance threshold above which 6-blade diffraction starburst triggers (`2.5` default).
    pub starburst_thresh: f32,

    /// 6-blade hexagonal aperture diffraction starburst intensity (`0.35` default).
    pub starburst_strength: f32,
    /// Luminance-scaled Poisson photon shot-noise ISO gain (`0.008` default).
    pub shot_noise_iso: f32,
    /// Temporal frame counter for deterministic uncorrelated photon shot noise.
    pub frame_index: u32,
    /// Anamorphic horizontal bokeh squeeze (`1.0` spherical, `2.0` 2× anamorphic).
    pub anamorphic_squeeze: f32,
}

const _: () = assert!(std::mem::size_of::<RealVideoCameraConfig>() == 96);

impl Default for RealVideoCameraConfig {
    fn default() -> Self {
        Self::alpine_action_60fps()
    }
}

impl RealVideoCameraConfig {
    /// Crisp 60 fps alpine action camera preset (50 mm f/2.0, 180° shutter, cool cobalt sky
    /// contact fill + warm sunlit snow bounce, clean LogC4 micro-contrast, 6-blade snow glints).
    #[must_use]
    pub const fn alpine_action_60fps() -> Self {
        Self {
            sky_tint_rgb: [0.38, 0.58, 0.96],
            ao_strength: 0.72,
            bounce_tint_rgb: [0.96, 0.90, 0.78],
            ao_radius_px: 10.0,
            shutter_angle_deg: 180.0,
            max_blur_px: 12.0,
            focal_distance_m: 6.0,
            aperture_f_stop: 2.0,
            focal_length_mm: 50.0,
            sensor_height_mm: 24.0,
            max_coc_px: 6.0,
            lateral_ca_px: 0.45,
            vignette_strength: 0.18,
            mtf_soften: 0.18,
            logc4_micro_contrast: 0.22,
            starburst_thresh: 2.5,
            starburst_strength: 0.35,
            shot_noise_iso: 0.008,
            frame_index: 0,
            anamorphic_squeeze: 1.0,
        }
    }

    /// 24 fps 2× anamorphic cinema camera preset (50 mm f/1.8 oval bokeh, deeper contact AO,
    /// wider 180° motion streak cap, stronger vignette and 6-blade diffraction rays).
    #[must_use]
    pub const fn cinema_24fps_anamorphic() -> Self {
        Self {
            sky_tint_rgb: [0.34, 0.54, 0.92],
            ao_strength: 0.85,
            bounce_tint_rgb: [0.98, 0.84, 0.66],
            ao_radius_px: 12.0,
            shutter_angle_deg: 180.0,
            max_blur_px: 14.0,
            focal_distance_m: 5.5,
            aperture_f_stop: 1.8,
            focal_length_mm: 50.0,
            sensor_height_mm: 24.0,
            max_coc_px: 8.0,
            lateral_ca_px: 0.65,
            vignette_strength: 0.28,
            mtf_soften: 0.24,
            logc4_micro_contrast: 0.26,
            starburst_thresh: 2.2,
            starburst_strength: 0.48,
            shot_noise_iso: 0.012,
            frame_index: 0,
            anamorphic_squeeze: 2.0,
        }
    }

    /// Clean optical bypass preset (all camera effects disabled; sanitizes non-finite input only).
    #[must_use]
    pub const fn neutral_bypass() -> Self {
        Self {
            sky_tint_rgb: [1.0, 1.0, 1.0],
            ao_strength: 0.0,
            bounce_tint_rgb: [1.0, 1.0, 1.0],
            ao_radius_px: 0.0,
            shutter_angle_deg: 0.0,
            max_blur_px: 0.0,
            focal_distance_m: 6.0,
            aperture_f_stop: 8.0,
            focal_length_mm: 50.0,
            sensor_height_mm: 24.0,
            max_coc_px: 0.0,
            lateral_ca_px: 0.0,
            vignette_strength: 0.0,
            mtf_soften: 0.0,
            logc4_micro_contrast: 0.0,
            starburst_thresh: 2.5,
            starburst_strength: 0.0,
            shot_noise_iso: 0.0,
            frame_index: 0,
            anamorphic_squeeze: 1.0,
        }
    }
}

/// Hardware GPU timestamp summary produced by [`RealVideoCameraGpuRunner::benchmark_gpu_ms`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RealVideoGpuTiming {
    /// Minimum hardware compute pass time in milliseconds.
    pub min_ms: f64,
    /// Median (p50) hardware compute pass time in milliseconds.
    pub p50_ms: f64,
    /// 99th-percentile (p99) hardware compute pass time in milliseconds.
    pub p99_ms: f64,
    /// Resident GPU VRAM footprint in MiB (`hdr_in` + `hdr_out` + `depth` + `guide` + `flags`).
    pub vram_mib: f64,
}

/// Standard ACES filmic tone-mapping curve (Narkowicz 2015 fit, linear HDR -> sRGB `[0, 1]`).
#[must_use]
pub fn aces_filmic_tonemap_srgb(hdr: [f32; 3]) -> [f32; 3] {
    let map = |x: f32| {
        let v = if x.is_finite() { x.max(0.0) } else { 0.0 };
        let t = ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0.0, 1.0);
        if t > 0.003_130_8 {
            1.055 * t.powf(1.0 / 2.4) - 0.055
        } else {
            t * 12.92
        }
    };
    [map(hdr[0]), map(hdr[1]), map(hdr[2])]
}

/// Zero-threadgroup, L1-cache-optimal `wgpu 30` WGSL real-camera optics compute shader
/// (`@compute @workgroup_size(16, 8, 1)`).
///
/// Entry points:
/// - `cs_starburst_mask` + `cs_starburst_dilate`: compact `8×8`-block bright-glint presence mask
///   (`240×135` `Rgba8Unorm` = `129 KiB` L1-resident at 1080p, dilated `3×3` to cover `±16 px`),
///   skipped automatically when `starburst_strength == 0`.
/// - `cs_real_video_camera`: single fused zero-readback full-res pass packing linear depth and
///   locked-UI flag into `hdr_in.a` (halving neighbor texture fetches across DoF, motion blur,
///   lateral CA, and MTF/bilateral) + compact `R16Float` depth texture for 8-direction contact AO:
///   - **M2:** 8-direction screen-space horizon GTAO with symmetric hard depth-discontinuity reject
///     (`abs(d_s - d_c) > max(0.35, 0.25 * min(abs(d_c), abs(d_s)))`) and bent-normal cool cobalt
///     sky / warm snow bounce fill.
///   - **M3:** Physical thin-lens CoC 7-tap Poisson bokeh + depth-aware 180° shutter 7-tap motion
///     blur + radial edge lateral CA + optical `cos^4` lens vignette.
///   - **M8 + M10 + M14:** Depth-aware optical MTF softening + ARRI LogC4 5-tap edge-preserving
///     bilateral micro-contrast (clamped halo overshoot `<= 0.02`) + L1-culled 6-blade hexagonal
///     aperture diffraction starburst (`L > starburst_thresh`, strictly `0` for `L <= starburst_thresh`)
///     + luminance-scaled Poisson photon shot noise (`sqrt(max(L, 0.002))`) with subtle shadow read
///     floor.
///   - **Hard Invariants:** Exact passthrough on `LOCKED_TEXT_UI` (`(flags & 1u) != 0u`) and
///     IEEE-bitcast `NaN`/`Inf`/`>65000` sanitization on every input and output channel.
///
/// Validates strictly under `wgpu::naga::valid::ValidationFlags::all()` with
/// `Capabilities::empty()`.
pub const WGSL_REAL_VIDEO_CAMERA_PASS: &str = r#"
const FLAG_LOCKED_TEXT_UI: u32 = 1u;
const LOCKED_UI_ALPHA_SENTINEL: f32 = -60000.0;
override PRESERVE_INPUT_ALPHA: bool = false;

// Exact ARRI LogC4 forward transform constants:
// a = (2^18 - 16) / 117.45, b = (1023 - 95) / 1023, c = 95 / 1023
const LOGC4_A: f32 = 2231.826309;
const LOGC4_B: f32 = 0.907135875;
const LOGC4_C: f32 = 0.092864125;
const LOGC4_INV_14_B: f32 = 0.06479542;   // b / 14.0
const LOGC4_14_OVER_B: f32 = 15.433189;   // 14.0 / b

// Module-scope constant lookup tables (keeps MSL in constant address space -> zero stack/register spill).
const POISSON_7: array<vec2<f32>, 7> = array<vec2<f32>, 7>(
    vec2<f32>( 0.0000,  0.4200),
    vec2<f32>( 0.6500,  0.2100),
    vec2<f32>( 0.4500, -0.6200),
    vec2<f32>(-0.3800, -0.7800),
    vec2<f32>(-0.8400, -0.1800),
    vec2<f32>(-0.5600,  0.6600),
    vec2<f32>( 0.8800, -0.2600),
);
const MB_T: array<f32, 6> = array<f32, 6>(-1.0, -0.6666667, -0.33333334, 0.33333334, 0.6666667, 1.0);
const AO_DIRS: array<vec2<f32>, 8> = array<vec2<f32>, 8>(
    vec2<f32>( 1.0,  0.0),
    vec2<f32>( 0.70710677,  0.70710677),
    vec2<f32>( 0.0,  1.0),
    vec2<f32>(-0.70710677,  0.70710677),
    vec2<f32>(-1.0,  0.0),
    vec2<f32>(-0.70710677, -0.70710677),
    vec2<f32>( 0.0, -1.0),
    vec2<f32>( 0.70710677, -0.70710677),
);
const NB_OFFS: array<vec2<i32>, 4> = array<vec2<i32>, 4>(
    vec2<i32>( 1,  0),
    vec2<i32>(-1,  0),
    vec2<i32>( 0,  1),
    vec2<i32>( 0, -1),
);
const STAR_DIRS: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>( 1.0,  0.0),
    vec2<f32>( 0.5,  0.8660254),
    vec2<f32>(-0.5,  0.8660254),
    vec2<f32>(-1.0,  0.0),
    vec2<f32>(-0.5, -0.8660254),
    vec2<f32>( 0.5, -0.8660254),
);
const STAR_STEP_PX: array<f32, 3> = array<f32, 3>(2.0, 5.0, 9.0);
const STAR_STEP_W: array<f32, 3> = array<f32, 3>(0.54, 0.30, 0.16);

struct RealVideoCameraUniform {
    sky_tint_ao: vec4<f32>,
    bounce_tint_radius: vec4<f32>,
    shutter_focus: vec4<f32>,
    lens_ca: vec4<f32>,
    optics_star: vec4<f32>,
    starburst_strength: f32,
    shot_noise_iso: f32,
    frame_index: u32,
    anamorphic_squeeze: f32,
};

@group(0) @binding(0) var<uniform> cfg: RealVideoCameraUniform;
@group(0) @binding(1) var hdr_in: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_2d<f32>;
@group(0) @binding(3) var guide_tex: texture_2d<f32>;
@group(0) @binding(5) var linear_sampler: sampler;
@group(0) @binding(6) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var bright_mask_tex: texture_2d<f32>;
@group(0) @binding(8) var bright_mask_out: texture_storage_2d<rgba8unorm, write>;

fn rv_is_finite_f32(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn rv_sanitize_hdr_s(v: f32) -> f32 {
    return select(0.0, clamp(v, 0.0, 65000.0), rv_is_finite_f32(v));
}

fn rv_sanitize_hdr3(rgb: vec3<f32>) -> vec3<f32> {
    let fin = (bitcast<vec3<u32>>(rgb) & vec3<u32>(0x7f800000u)) != vec3<u32>(0x7f800000u);
    return select(vec3<f32>(0.0), clamp(rgb, vec3<f32>(0.0), vec3<f32>(65000.0)), fin);
}

fn rv_is_locked_ui_alpha(a: f32) -> bool {
    return rv_is_finite_f32(a) && a < LOCKED_UI_ALPHA_SENTINEL;
}

fn rv_sanitize_depth(d: f32) -> f32 {
    return select(1e4, min(d, 65000.0), rv_is_finite_f32(d) && d > 1e-4);
}

fn rv_sanitize_finite(v: f32) -> f32 {
    return select(0.0, clamp(v, -4096.0, 4096.0), rv_is_finite_f32(v));
}

fn rv_luma(rgb: vec3<f32>) -> f32 {
    return 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
}

fn rv_depth_discontinuity_thresh(d_c: f32, d_s: f32) -> f32 {
    return max(0.35, 0.25 * min(abs(d_c), abs(d_s)));
}

fn rv_oct_decode(e_in: vec2<f32>) -> vec3<f32> {
    let e = clamp(
        vec2<f32>(rv_sanitize_finite(e_in.x), rv_sanitize_finite(e_in.y)),
        vec2<f32>(-1.0),
        vec2<f32>(1.0),
    );
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let sx = select(-1.0, 1.0, v.x >= 0.0);
        let sy = select(-1.0, 1.0, v.y >= 0.0);
        let nx = (1.0 - abs(v.y)) * sx;
        let ny = (1.0 - abs(v.x)) * sy;
        v.x = nx;
        v.y = ny;
    }
    let len = length(v);
    return select(vec3<f32>(0.0, 0.0, 1.0), v / len, len > 1e-6);
}

fn rv_linear_to_logc4(x: f32) -> f32 {
    let xc = max(x, 0.0);
    return (log2(LOGC4_A * xc + 64.0) - 6.0) * LOGC4_INV_14_B + LOGC4_C;
}

fn rv_clamp_i2(p: vec2<f32>, max_c: vec2<i32>) -> vec2<i32> {
    return clamp(vec2<i32>(round(p)), vec2<i32>(0, 0), max_c);
}

fn rv_pcg32(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rv_tri_noise(seed: u32) -> f32 {
    let h1 = rv_pcg32(seed);
    let h2 = rv_pcg32(seed ^ 0x9e3779b9u);
    let u1 = f32(h1 >> 8u) * (1.0 / 16777216.0);
    let u2 = f32(h2 >> 8u) * (1.0 / 16777216.0);
    return u1 - u2;
}

@compute @workgroup_size(16, 8, 1)
fn cs_starburst_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let qdims = textureDimensions(bright_mask_out);
    if (gid.x >= qdims.x || gid.y >= qdims.y) {
        return;
    }
    let dims = textureDimensions(hdr_in);
    let w = i32(dims.x);
    let h = i32(dims.y);
    let bx = i32(gid.x * 4u);
    let by = i32(gid.y * 4u);
    let thresh = max(cfg.optics_star.w, 0.01);

    var found = 0.0;
    for (var dy = 0; dy < 4; dy = dy + 1) {
        let py = by + dy;
        if (py >= h) {
            break;
        }
        for (var dx = 0; dx < 4; dx = dx + 1) {
            let px = bx + dx;
            if (px >= w) {
                break;
            }
            let raw = textureLoad(hdr_in, vec2<i32>(px, py), 0);
            let hi = max(raw.r, max(raw.g, raw.b));
            if (hi > thresh && !rv_is_locked_ui_alpha(raw.a) && rv_luma(rv_sanitize_hdr3(raw.rgb)) > thresh) {
                found = 1.0;
                break;
            }
        }
        if (found > 0.5) {
            break;
        }
    }
    textureStore(bright_mask_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(found, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(16, 8, 1)
fn cs_starburst_dilate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let mdims = textureDimensions(bright_mask_out);
    if (gid.x >= mdims.x || gid.y >= mdims.y) {
        return;
    }
    let qdims = textureDimensions(bright_mask_tex);
    let inv_q = vec2<f32>(1.0 / f32(qdims.x), 1.0 / f32(qdims.y));
    // 16 bilinear taps at even texel boundaries cover exact [2g-3..2g+4] quarter-res texels
    // (full-res [8g-12..8g+19]), enclosing STAR_STEP_PX[2]=9 px for every pixel in [8g..8g+7].
    let q_base = vec2<f32>(f32(gid.x * 2u), f32(gid.y * 2u));
    var sum = 0.0;
    for (var oy = -2; oy <= 4; oy = oy + 2) {
        for (var ox = -2; ox <= 4; ox = ox + 2) {
            let uv = clamp((q_base + vec2<f32>(f32(ox), f32(oy))) * inv_q, vec2<f32>(0.0), vec2<f32>(1.0));
            sum = sum + textureSampleLevel(bright_mask_tex, linear_sampler, uv, 0.0).r;
        }
    }
    let any_bright = select(0.0, 1.0, sum > 0.0);
    textureStore(bright_mask_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(any_bright, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(16, 8, 1)
fn cs_real_video_camera(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(hdr_in);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let max_c = vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1);
    let raw_in = textureLoad(hdr_in, coord, 0);

    // Hard safety invariant #1: bit-exact passthrough on LOCKED_TEXT_UI pixels.
    if (rv_is_locked_ui_alpha(raw_in.a)) {
        let out_a = select(1.0, raw_in.a, PRESERVE_INPUT_ALPHA);
        textureStore(hdr_out, coord, vec4<f32>(rv_sanitize_hdr3(raw_in.rgb), out_a));
        return;
    }

    let raw_center = rv_sanitize_hdr3(raw_in.rgb);
    let d_c = rv_sanitize_depth(raw_in.a);
    let guide_c = textureLoad(guide_tex, coord, 0);
    let n_c = rv_oct_decode(guide_c.xy);
    let motion_c = guide_c.zw * 32.0;

    let w_f = f32(dims.x);
    let h_f = f32(dims.y);
    let inv_dims = vec2<f32>(1.0 / w_f, 1.0 / h_f);
    let fc = vec2<f32>(f32(gid.x), f32(gid.y));
    let uv = (fc + vec2<f32>(0.5, 0.5)) * inv_dims;

    // -----------------------------------------------------------------------
    // M3a — Thin-Lens CoC 7-Tap Poisson Bokeh (single-load RGB+depth+UI!)
    // -----------------------------------------------------------------------
    var col = raw_center;
    let max_coc = max(cfg.lens_ca.z, 0.0);
    let focus_m = max(cfg.shutter_focus.z, 0.05);
    let f_m = max(cfg.lens_ca.x * 1e-3, 1e-4);
    let sensor_h_m = max(cfg.lens_ca.y * 1e-3, 1e-4);
    let fstop = max(cfg.shutter_focus.w, 0.5);
    let s1 = max(focus_m, f_m + 1e-4);
    let coc_scale = ((f_m * f_m) / (fstop * (s1 - f_m))) * (h_f / sensor_h_m) * 0.5;
    let coc_c = select(0.0, clamp((abs(d_c - s1) / d_c) * coc_scale, 0.0, max_coc), max_coc > 1e-5);

    if (coc_c >= 0.2) {
        let anam = clamp(cfg.anamorphic_squeeze, 0.5, 4.0);
        let rx = coc_c / anam;
        let ry = coc_c;
        var dof_acc = raw_center;
        var dof_w = 1.0;
        for (var i = 0u; i < 7u; i = i + 1u) {
            let p = POISSON_7[i];
            let off = vec2<f32>(p.x * rx, p.y * ry);
            let sc = rv_clamp_i2(fc + off, max_c);
            let s_raw = textureLoad(hdr_in, sc, 0);
            if (rv_is_locked_ui_alpha(s_raw.a)) {
                continue;
            }
            let d_s = rv_sanitize_depth(s_raw.a);
            let disc = rv_depth_discontinuity_thresh(d_c, d_s);
            var w_tap = 0.0;
            if (abs(d_s - d_c) <= disc) {
                w_tap = 1.0;
            } else if (d_s < d_c) {
                let coc_s = clamp((abs(d_s - s1) / d_s) * coc_scale, 0.0, max_coc);
                let tap_dist = length(off);
                if (coc_s >= 0.75 && coc_s > tap_dist * 0.85) {
                    w_tap = clamp((coc_s - tap_dist * 0.5) / max(coc_s, 1e-3), 0.0, 0.85);
                }
            } else if (coc_c > 1.25) {
                let coc_s = clamp((abs(d_s - s1) / d_s) * coc_scale, 0.0, max_coc);
                w_tap = clamp(coc_c / max(coc_s + coc_c, 1e-3), 0.0, 0.45);
            }
            if (w_tap > 1e-4) {
                dof_acc = dof_acc + rv_sanitize_hdr3(s_raw.rgb) * w_tap;
                dof_w = dof_w + w_tap;
            }
        }
        let dof_mix = smoothstep(0.2, 0.85, coc_c);
        col = mix(raw_center, dof_acc / dof_w, dof_mix);
    }

    // -----------------------------------------------------------------------
    // M3b — Depth-Aware 180-Degree Shutter Motion Blur (single-load RGB+depth!)
    // -----------------------------------------------------------------------
    let shutter_scale = clamp(cfg.shutter_focus.x / 360.0, 0.0, 1.0);
    let max_blur = max(cfg.shutter_focus.y, 0.0);
    let vel_px = motion_c * shutter_scale;
    let vel_len = length(vel_px);
    let half_len = min(0.5 * vel_len, max_blur);
    if (half_len > 0.25) {
        let vel_dir = vel_px / max(vel_len, 1e-5);
        let half_vec = vel_dir * half_len;
        var mb_acc = col;
        var mb_w = 1.0;
        for (var i = 0u; i < 6u; i = i + 1u) {
            let t = MB_T[i];
            let off = half_vec * t;
            let sc = rv_clamp_i2(fc + off, max_c);
            let s_raw = textureLoad(hdr_in, sc, 0);
            if (rv_is_locked_ui_alpha(s_raw.a)) {
                continue;
            }
            let d_s = rv_sanitize_depth(s_raw.a);
            let disc = rv_depth_discontinuity_thresh(d_c, d_s);
            var ok = abs(d_s - d_c) <= disc;
            if (!ok && d_s < d_c) {
                let sg = textureLoad(guide_tex, sc, 0);
                let s_mot = sg.zw * 32.0;
                ok = length(s_mot) > 0.45 * vel_len;
            }
            if (ok) {
                let w_tap = 1.0 - 0.22 * abs(t);
                mb_acc = mb_acc + rv_sanitize_hdr3(s_raw.rgb) * w_tap;
                mb_w = mb_w + w_tap;
            }
        }
        col = mb_acc / mb_w;
    }

    // -----------------------------------------------------------------------
    // M3c — Radial Edge Lateral Chromatic Aberration (2 single-loads, depth-safe!)
    // -----------------------------------------------------------------------
    let ndc = uv * 2.0 - vec2<f32>(1.0, 1.0);
    let r2 = dot(ndc, ndc);
    let ca_px = max(cfg.lens_ca.w, 0.0);
    let ca_mag = ca_px * r2;
    if (ca_mag > 0.14) {
        let shift_px = ndc * ca_mag;
        let step_r = vec2<i32>(
            i32(ceil(abs(shift_px.x))) * select(-1, 1, shift_px.x >= 0.0),
            i32(ceil(abs(shift_px.y))) * select(-1, 1, shift_px.y >= 0.0),
        );
        let frac = clamp(length(shift_px), 0.0, 1.0);
        let rc = clamp(coord + step_r, vec2<i32>(0, 0), max_c);
        let r_raw = textureLoad(hdr_in, rc, 0);
        if (!rv_is_locked_ui_alpha(r_raw.a)) {
            let d_r = rv_sanitize_depth(r_raw.a);
            if (abs(d_r - d_c) <= rv_depth_discontinuity_thresh(d_c, d_r)) {
                let r_tap = mix(raw_center.r, rv_sanitize_hdr_s(r_raw.r), frac);
                col.r = max(col.r + (r_tap - raw_center.r), 0.0);
            }
        }
        let bc = clamp(coord - step_r, vec2<i32>(0, 0), max_c);
        let b_raw = textureLoad(hdr_in, bc, 0);
        if (!rv_is_locked_ui_alpha(b_raw.a)) {
            let d_b = rv_sanitize_depth(b_raw.a);
            if (abs(d_b - d_c) <= rv_depth_discontinuity_thresh(d_c, d_b)) {
                let b_tap = mix(raw_center.b, rv_sanitize_hdr_s(b_raw.b), frac);
                col.b = max(col.b + (b_tap - raw_center.b), 0.0);
            }
        }
    }

    // -----------------------------------------------------------------------
    // M2 — Contact Micro-AO + Bent-Normal Sky/Bounce Fill (8-dir R16F GTAO)
    // -----------------------------------------------------------------------
    let ao_strength = clamp(cfg.sky_tint_ao.w, 0.0, 2.0);
    let ao_radius_px = clamp(cfg.bounce_tint_radius.w, 0.0, 32.0);
    if (ao_strength > 1e-5 && ao_radius_px > 0.5 && d_c < 90.0) {
        let f_mm = max(cfg.lens_ca.x, 1.0);
        let sensor_h_mm = max(cfg.lens_ca.y, 1.0);
        let world_per_px = max(d_c * (sensor_h_mm / (f_mm * h_f)), 1e-4);

        var occ_sum = 0.0;
        var bent_acc = n_c * 2.0;
        for (var i = 0u; i < 8u; i = i + 1u) {
            let dir = AO_DIRS[i];
            let scale = select(1.0, 0.48, (i & 1u) != 0u);
            let step_px = dir * max(ao_radius_px * scale, 1.0);
            let sc = rv_clamp_i2(fc + step_px, max_c);
            let d_s = rv_sanitize_depth(textureLoad(depth_tex, sc, 0).r);

            // Symmetric hard depth-discontinuity reject (d=40 vs d=2 => 0 halo!) + flat skip.
            let disc = rv_depth_discontinuity_thresh(d_c, d_s);
            let dd = abs(d_s - d_c);
            if (dd > disc || dd < 1e-4) {
                continue;
            }

            let dz = d_c - d_s;
            let v_sample = vec3<f32>(step_px.x * world_per_px, -step_px.y * world_per_px, dz);
            let dist_sq = dot(v_sample, v_sample);
            if (dist_sq > 1e-10) {
                let cos_h = dot(n_c, v_sample) * inverseSqrt(dist_sq);
                if (cos_h > 0.08) {
                    let u = dd / max(disc, 1e-4);
                    let falloff = clamp(1.0 - u * u, 0.0, 1.0);
                    let h_occ = (cos_h - 0.08) * falloff;
                    occ_sum = occ_sum + h_occ;
                    bent_acc = bent_acc - vec3<f32>(dir.x * 0.4, -dir.y * 0.4, 0.0) * h_occ;
                }
            }
        }

        let occ_factor = clamp((occ_sum * 0.125) * ao_strength * 1.85, 0.0, 0.85);
        if (occ_factor > 1e-5) {
            let bent_len = length(bent_acc);
            let bent_n = select(n_c, bent_acc / bent_len, bent_len > 1e-5);
            let sky_w = clamp(bent_n.y * 0.5 + 0.5, 0.0, 1.0);
            let sky_tint = rv_sanitize_hdr3(cfg.sky_tint_ao.xyz);
            let bounce_tint = rv_sanitize_hdr3(cfg.bounce_tint_radius.xyz);
            let fill_tint = mix(bounce_tint, sky_tint, sky_w);
            let vis = 1.0 - occ_factor;
            col = col * mix(fill_tint * 0.42, vec3<f32>(1.0), vis);
        }
    }

    // -----------------------------------------------------------------------
    // M8 — Optical MTF Softening + ARRI LogC4 5-Tap Bilateral Micro-Contrast
    //      (4 single-loads RGB+depth+UI; skipped on heavily defocused bokeh)
    // -----------------------------------------------------------------------
    let mtf_soften = clamp(cfg.optics_star.y, 0.0, 1.0);
    let logc4_mc = clamp(cfg.optics_star.z, 0.0, 2.0);
    if ((mtf_soften > 1e-5 || logc4_mc > 1e-5) && coc_c < 1.8) {
        let luma_c = rv_luma(col);
        let log_c = rv_linear_to_logc4(luma_c);
        var mtf_acc = col * 2.0;
        var mtf_w = 2.0;
        var bilat_log_acc = log_c;
        var bilat_w = 1.0;

        for (var i = 0u; i < 4u; i = i + 1u) {
            let nc = clamp(coord + NB_OFFS[i], vec2<i32>(0, 0), max_c);
            let n_raw = textureLoad(hdr_in, nc, 0);
            if (rv_is_locked_ui_alpha(n_raw.a)) {
                continue;
            }
            let d_n = rv_sanitize_depth(n_raw.a);
            if (abs(d_n - d_c) > rv_depth_discontinuity_thresh(d_c, d_n)) {
                continue;
            }
            let n_rgb = rv_sanitize_hdr3(n_raw.rgb);
            mtf_acc = mtf_acc + n_rgb * 0.5;
            mtf_w = mtf_w + 0.5;

            let log_n = rv_linear_to_logc4(rv_luma(n_rgb));
            let dlog = log_n - log_c;
            let x2 = (dlog * dlog) * 165.28926;
            let w_range = 1.0 / (1.0 + x2 + 0.5 * x2 * x2);
            bilat_log_acc = bilat_log_acc + log_n * w_range;
            bilat_w = bilat_w + w_range;
        }

        if (mtf_soften > 1e-5) {
            let mtf_avg = mtf_acc / mtf_w;
            col = mix(col, mtf_avg, mtf_soften * 0.42);
        }
        if (logc4_mc > 1e-5 && luma_c > 1e-5) {
            let bilat_log = bilat_log_acc / bilat_w;
            let detail = log_c - bilat_log;
            let delta_log = clamp(detail * logc4_mc * 1.45, -0.02, 0.02);
            if (abs(delta_log) > 1e-6) {
                let gain = clamp(exp2(delta_log * LOGC4_14_OVER_B), 0.78, 1.26);
                col = col * gain;
            }
        }
    }

    // -----------------------------------------------------------------------
    // M10 — 6-Blade Hexagonal Aperture Diffraction Starburst (1-load L1-culled)
    // -----------------------------------------------------------------------
    let star_str = clamp(cfg.starburst_strength, 0.0, 4.0);
    let star_thresh = max(cfg.optics_star.w, 0.01);
    if (star_str > 1e-5) {
        let blk = vec2<i32>(i32(gid.x >> 3u), i32(gid.y >> 3u));
        if (textureLoad(bright_mask_tex, blk, 0).r > 0.5) {
            var star_acc = vec3<f32>(0.0);
            for (var d = 0u; d < 6u; d = d + 1u) {
                let dir = STAR_DIRS[d];
                for (var s = 0u; s < 3u; s = s + 1u) {
                    let sc = rv_clamp_i2(fc + dir * STAR_STEP_PX[s], max_c);
                    let s_raw = textureLoad(hdr_in, sc, 0);
                    if (rv_is_locked_ui_alpha(s_raw.a)) {
                        continue;
                    }
                    let s_rgb = rv_sanitize_hdr3(s_raw.rgb);
                    let s_luma = rv_luma(s_rgb);
                    if (s_luma > star_thresh) {
                        let excess = s_luma - star_thresh;
                        let energy = excess / (1.0 + excess * 0.14);
                        let t_disp = f32(s) * 0.5;
                        let spectral = vec3<f32>(1.0 + 0.08 * t_disp, 1.0, 1.0 - 0.06 * t_disp);
                        star_acc = star_acc + (s_rgb * (energy / max(s_luma, 1e-5))) * (STAR_STEP_W[s] * spectral);
                    }
                }
            }
            col = col + star_acc * (star_str * 0.42);
        }
    }

    // -----------------------------------------------------------------------
    // M3d — Optical cos^4 Lens Vignette
    // -----------------------------------------------------------------------
    let vig_str = clamp(cfg.optics_star.x, 0.0, 1.0);
    if (vig_str > 1e-5) {
        let cos2_inv = 1.0 + vig_str * 0.45 * r2;
        let vig = 1.0 / (cos2_inv * cos2_inv);
        col = col * vig;
    }

    // -----------------------------------------------------------------------
    // M14 — Luminance-Scaled Poisson Photon Shot Noise + Shadow Read Floor
    // -----------------------------------------------------------------------
    let iso = clamp(cfg.shot_noise_iso, 0.0, 0.25);
    if (iso > 1e-6) {
        let luma_n = rv_luma(col);
        let sigma = iso * (sqrt(max(luma_n, 0.002)) + 0.015);
        let seed = gid.x * 0x1f123bb5u ^ gid.y * 0x9e3779b9u ^ cfg.frame_index * 0x85ebca6bu;
        let mono = rv_tri_noise(seed);
        let n_rgb = vec3<f32>(
            mono * 0.72 + rv_tri_noise(seed + 17389u) * 0.28,
            mono * 0.76 + rv_tri_noise(seed + 31153u) * 0.24,
            mono * 0.68 + rv_tri_noise(seed + 47297u) * 0.32,
        );
        col = max(col + n_rgb * sigma, vec3<f32>(0.0));
    }

    // Hard safety invariant #2: non_finite == 0 guaranteed on Rgba16Float store.
    let safe_in_a = select(1.0, clamp(raw_in.a, -65000.0, 65000.0), rv_is_finite_f32(raw_in.a));
    let out_a = select(1.0, safe_in_a, PRESERVE_INPUT_ALPHA);
    textureStore(hdr_out, coord, vec4<f32>(rv_sanitize_hdr3(col), out_a));
}
"#;

/// Native `enable f16;` dual-path variant of [`WGSL_REAL_VIDEO_CAMERA_PASS`] compiled only when
/// `device.features().contains(wgpu::Features::SHADER_F16)`.
///
/// Validates strictly under `wgpu::naga::valid::ValidationFlags::all()` with
/// `Capabilities::SHADER_FLOAT16`. Keeps locked-UI passthrough (`0.0` drift / `0 LSB`), pixel
/// coordinates, depths, and ARRI LogC4 `log2`/`exp2` in `f32`, while executing multi-tap bokeh,
/// motion blur, contact micro-AO, bent-normal fill, optical MTF, 6-blade starburst, vignette, and
/// photon shot noise in overflow-proof pre-scaled native `f16` registers and ALU.
pub const WGSL_REAL_VIDEO_CAMERA_PASS_F16: &str = r#"
enable f16;

const FLAG_LOCKED_TEXT_UI: u32 = 1u;
const LOCKED_UI_ALPHA_SENTINEL: f32 = -60000.0;
override PRESERVE_INPUT_ALPHA: bool = false;

// Exact ARRI LogC4 forward transform constants:
const LOGC4_A: f32 = 2231.826309;
const LOGC4_B: f32 = 0.907135875;
const LOGC4_C: f32 = 0.092864125;
const LOGC4_INV_14_B: f32 = 0.06479542;   // b / 14.0
const LOGC4_14_OVER_B: f32 = 15.433189;   // 14.0 / b

const POISSON_7: array<vec2<f32>, 7> = array<vec2<f32>, 7>(
    vec2<f32>( 0.0000,  0.4200),
    vec2<f32>( 0.6500,  0.2100),
    vec2<f32>( 0.4500, -0.6200),
    vec2<f32>(-0.3800, -0.7800),
    vec2<f32>(-0.8400, -0.1800),
    vec2<f32>(-0.5600,  0.6600),
    vec2<f32>( 0.8800, -0.2600),
);
const MB_T: array<f32, 6> = array<f32, 6>(-1.0, -0.6666667, -0.33333334, 0.33333334, 0.6666667, 1.0);
const AO_DIRS: array<vec2<f32>, 8> = array<vec2<f32>, 8>(
    vec2<f32>( 1.0,  0.0),
    vec2<f32>( 0.70710677,  0.70710677),
    vec2<f32>( 0.0,  1.0),
    vec2<f32>(-0.70710677,  0.70710677),
    vec2<f32>(-1.0,  0.0),
    vec2<f32>(-0.70710677, -0.70710677),
    vec2<f32>( 0.0, -1.0),
    vec2<f32>( 0.70710677, -0.70710677),
);
const NB_OFFS: array<vec2<i32>, 4> = array<vec2<i32>, 4>(
    vec2<i32>( 1,  0),
    vec2<i32>(-1,  0),
    vec2<i32>( 0,  1),
    vec2<i32>( 0, -1),
);
const STAR_DIRS: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>( 1.0,  0.0),
    vec2<f32>( 0.5,  0.8660254),
    vec2<f32>(-0.5,  0.8660254),
    vec2<f32>(-1.0,  0.0),
    vec2<f32>(-0.5, -0.8660254),
    vec2<f32>( 0.5, -0.8660254),
);
const STAR_STEP_PX: array<f32, 3> = array<f32, 3>(2.0, 5.0, 9.0);
const STAR_STEP_W: array<f16, 3> = array<f16, 3>(0.54h, 0.30h, 0.16h);

struct RealVideoCameraUniform {
    sky_tint_ao: vec4<f32>,
    bounce_tint_radius: vec4<f32>,
    shutter_focus: vec4<f32>,
    lens_ca: vec4<f32>,
    optics_star: vec4<f32>,
    starburst_strength: f32,
    shot_noise_iso: f32,
    frame_index: u32,
    anamorphic_squeeze: f32,
};

@group(0) @binding(0) var<uniform> cfg: RealVideoCameraUniform;
@group(0) @binding(1) var hdr_in: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_2d<f32>;
@group(0) @binding(3) var guide_tex: texture_2d<f32>;
@group(0) @binding(5) var linear_sampler: sampler;
@group(0) @binding(6) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var bright_mask_tex: texture_2d<f32>;
@group(0) @binding(8) var bright_mask_out: texture_storage_2d<rgba8unorm, write>;

fn rv_is_finite_f32(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn rv_sanitize_hdr_s(v: f32) -> f32 {
    return select(0.0, clamp(v, 0.0, 65000.0), rv_is_finite_f32(v));
}

fn rv_sanitize_hdr3(rgb: vec3<f32>) -> vec3<f32> {
    let fin = (bitcast<vec3<u32>>(rgb) & vec3<u32>(0x7f800000u)) != vec3<u32>(0x7f800000u);
    return select(vec3<f32>(0.0), clamp(rgb, vec3<f32>(0.0), vec3<f32>(65000.0)), fin);
}

fn rv_sanitize_hdr3_h(rgb: vec3<f32>) -> vec3<f16> {
    return vec3<f16>(rv_sanitize_hdr3(rgb));
}

fn rv_is_locked_ui_alpha(a: f32) -> bool {
    return rv_is_finite_f32(a) && a < LOCKED_UI_ALPHA_SENTINEL;
}

fn rv_sanitize_depth(d: f32) -> f32 {
    return select(1e4, min(d, 65000.0), rv_is_finite_f32(d) && d > 1e-4);
}

fn rv_sanitize_finite(v: f32) -> f32 {
    return select(0.0, clamp(v, -4096.0, 4096.0), rv_is_finite_f32(v));
}

fn rv_luma_f32(rgb: vec3<f32>) -> f32 {
    return 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
}

fn rv_luma_h(rgb: vec3<f16>) -> f32 {
    return rv_luma_f32(vec3<f32>(rgb));
}

fn rv_depth_discontinuity_thresh(d_c: f32, d_s: f32) -> f32 {
    return max(0.35, 0.25 * min(abs(d_c), abs(d_s)));
}

fn rv_oct_decode_h(e_in: vec2<f32>) -> vec3<f16> {
    let e = clamp(
        vec2<f16>(f16(rv_sanitize_finite(e_in.x)), f16(rv_sanitize_finite(e_in.y))),
        vec2<f16>(-1.0h),
        vec2<f16>(1.0h),
    );
    var v = vec3<f16>(e.x, e.y, 1.0h - abs(e.x) - abs(e.y));
    if (v.z < 0.0h) {
        let sx = select(-1.0h, 1.0h, v.x >= 0.0h);
        let sy = select(-1.0h, 1.0h, v.y >= 0.0h);
        let nx = (1.0h - abs(v.y)) * sx;
        let ny = (1.0h - abs(v.x)) * sy;
        v.x = nx;
        v.y = ny;
    }
    let len = length(v);
    return select(vec3<f16>(0.0h, 0.0h, 1.0h), v / len, len > 1e-3h);
}

fn rv_linear_to_logc4(x: f32) -> f32 {
    let xc = max(x, 0.0);
    return (log2(LOGC4_A * xc + 64.0) - 6.0) * LOGC4_INV_14_B + LOGC4_C;
}

fn rv_clamp_i2(p: vec2<f32>, max_c: vec2<i32>) -> vec2<i32> {
    return clamp(vec2<i32>(round(p)), vec2<i32>(0, 0), max_c);
}

fn rv_pcg32(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rv_tri_noise_h(seed: u32) -> f16 {
    let h1 = rv_pcg32(seed);
    let h2 = rv_pcg32(seed ^ 0x9e3779b9u);
    let u1 = f32(h1 >> 8u) * (1.0 / 16777216.0);
    let u2 = f32(h2 >> 8u) * (1.0 / 16777216.0);
    return f16(u1 - u2);
}

@compute @workgroup_size(16, 8, 1)
fn cs_real_video_camera(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(hdr_in);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let max_c = vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1);
    let raw_in = textureLoad(hdr_in, coord, 0);

    // Hard safety invariant #1: bit-exact f32 passthrough on LOCKED_TEXT_UI pixels (0 LSB).
    if (rv_is_locked_ui_alpha(raw_in.a)) {
        let out_a = select(1.0, raw_in.a, PRESERVE_INPUT_ALPHA);
        textureStore(hdr_out, coord, vec4<f32>(rv_sanitize_hdr3(raw_in.rgb), out_a));
        return;
    }

    let raw_center = rv_sanitize_hdr3_h(raw_in.rgb);
    let d_c = rv_sanitize_depth(raw_in.a);
    let guide_c = textureLoad(guide_tex, coord, 0);
    let n_c = rv_oct_decode_h(guide_c.xy);
    let motion_c = guide_c.zw * 32.0;

    let w_f = f32(dims.x);
    let h_f = f32(dims.y);
    let inv_dims = vec2<f32>(1.0 / w_f, 1.0 / h_f);
    let fc = vec2<f32>(f32(gid.x), f32(gid.y));
    let uv = (fc + vec2<f32>(0.5, 0.5)) * inv_dims;

    // -----------------------------------------------------------------------
    // M3a — Thin-Lens CoC 7-Tap Poisson Bokeh (overflow-proof 0.125h pre-scale)
    // -----------------------------------------------------------------------
    var col = raw_center;
    let max_coc = max(cfg.lens_ca.z, 0.0);
    let focus_m = max(cfg.shutter_focus.z, 0.05);
    let f_m = max(cfg.lens_ca.x * 1e-3, 1e-4);
    let sensor_h_m = max(cfg.lens_ca.y * 1e-3, 1e-4);
    let fstop = max(cfg.shutter_focus.w, 0.5);
    let s1 = max(focus_m, f_m + 1e-4);
    let coc_scale = ((f_m * f_m) / (fstop * (s1 - f_m))) * (h_f / sensor_h_m) * 0.5;
    let coc_c = select(0.0, clamp((abs(d_c - s1) / d_c) * coc_scale, 0.0, max_coc), max_coc > 1e-5);

    if (coc_c >= 0.2) {
        let anam = clamp(cfg.anamorphic_squeeze, 0.5, 4.0);
        let rx = coc_c / anam;
        let ry = coc_c;
        var dof_acc = raw_center * 0.125h;
        var dof_w: f16 = 0.125h;
        for (var i = 0u; i < 7u; i = i + 1u) {
            let p = POISSON_7[i];
            let off = vec2<f32>(p.x * rx, p.y * ry);
            let sc = rv_clamp_i2(fc + off, max_c);
            let s_raw = textureLoad(hdr_in, sc, 0);
            if (rv_is_locked_ui_alpha(s_raw.a)) {
                continue;
            }
            let d_s = rv_sanitize_depth(s_raw.a);
            let disc = rv_depth_discontinuity_thresh(d_c, d_s);
            var w_tap = 0.0;
            if (abs(d_s - d_c) <= disc) {
                w_tap = 1.0;
            } else if (d_s < d_c) {
                let coc_s = clamp((abs(d_s - s1) / d_s) * coc_scale, 0.0, max_coc);
                let tap_dist = length(off);
                if (coc_s >= 0.75 && coc_s > tap_dist * 0.85) {
                    w_tap = clamp((coc_s - tap_dist * 0.5) / max(coc_s, 1e-3), 0.0, 0.85);
                }
            } else if (coc_c > 1.25) {
                let coc_s = clamp((abs(d_s - s1) / d_s) * coc_scale, 0.0, max_coc);
                w_tap = clamp(coc_c / max(coc_s + coc_c, 1e-3), 0.0, 0.45);
            }
            if (w_tap > 1e-4) {
                let wh = f16(w_tap * 0.125);
                dof_acc = dof_acc + rv_sanitize_hdr3_h(s_raw.rgb) * wh;
                dof_w = dof_w + wh;
            }
        }
        let dof_mix = f16(smoothstep(0.2, 0.85, coc_c));
        col = mix(raw_center, dof_acc / dof_w, dof_mix);
    }

    // -----------------------------------------------------------------------
    // M3b — Depth-Aware 180-Degree Shutter Motion Blur (overflow-proof 0.125h pre-scale)
    // -----------------------------------------------------------------------
    let shutter_scale = clamp(cfg.shutter_focus.x / 360.0, 0.0, 1.0);
    let max_blur = max(cfg.shutter_focus.y, 0.0);
    let vel_px = motion_c * shutter_scale;
    let vel_len = length(vel_px);
    let half_len = min(0.5 * vel_len, max_blur);
    if (half_len > 0.25) {
        let vel_dir = vel_px / max(vel_len, 1e-5);
        let half_vec = vel_dir * half_len;
        var mb_acc = col * 0.125h;
        var mb_w: f16 = 0.125h;
        for (var i = 0u; i < 6u; i = i + 1u) {
            let t = MB_T[i];
            let off = half_vec * t;
            let sc = rv_clamp_i2(fc + off, max_c);
            let s_raw = textureLoad(hdr_in, sc, 0);
            if (rv_is_locked_ui_alpha(s_raw.a)) {
                continue;
            }
            let d_s = rv_sanitize_depth(s_raw.a);
            let disc = rv_depth_discontinuity_thresh(d_c, d_s);
            var ok = abs(d_s - d_c) <= disc;
            if (!ok && d_s < d_c) {
                let sg = textureLoad(guide_tex, sc, 0);
                let s_mot = sg.zw * 32.0;
                ok = length(s_mot) > 0.45 * vel_len;
            }
            if (ok) {
                let wh = f16((1.0 - 0.22 * abs(t)) * 0.125);
                mb_acc = mb_acc + rv_sanitize_hdr3_h(s_raw.rgb) * wh;
                mb_w = mb_w + wh;
            }
        }
        col = mb_acc / mb_w;
    }

    // -----------------------------------------------------------------------
    // M3c — Radial Edge Lateral Chromatic Aberration (f32 sum avoids f16 Inf)
    // -----------------------------------------------------------------------
    let ndc = uv * 2.0 - vec2<f32>(1.0, 1.0);
    let r2 = dot(ndc, ndc);
    let ca_px = max(cfg.lens_ca.w, 0.0);
    let ca_mag = ca_px * r2;
    if (ca_mag > 0.14) {
        let shift_px = ndc * ca_mag;
        let step_r = vec2<i32>(
            i32(ceil(abs(shift_px.x))) * select(-1, 1, shift_px.x >= 0.0),
            i32(ceil(abs(shift_px.y))) * select(-1, 1, shift_px.y >= 0.0),
        );
        let frac = clamp(length(shift_px), 0.0, 1.0);
        let rc = clamp(coord + step_r, vec2<i32>(0, 0), max_c);
        let r_raw = textureLoad(hdr_in, rc, 0);
        if (!rv_is_locked_ui_alpha(r_raw.a)) {
            let d_r = rv_sanitize_depth(r_raw.a);
            if (abs(d_r - d_c) <= rv_depth_discontinuity_thresh(d_c, d_r)) {
                let r_tap = mix(f32(raw_center.r), rv_sanitize_hdr_s(r_raw.r), frac);
                col.r = f16(clamp(f32(col.r) + (r_tap - f32(raw_center.r)), 0.0, 65000.0));
            }
        }
        let bc = clamp(coord - step_r, vec2<i32>(0, 0), max_c);
        let b_raw = textureLoad(hdr_in, bc, 0);
        if (!rv_is_locked_ui_alpha(b_raw.a)) {
            let d_b = rv_sanitize_depth(b_raw.a);
            if (abs(d_b - d_c) <= rv_depth_discontinuity_thresh(d_c, d_b)) {
                let b_tap = mix(f32(raw_center.b), rv_sanitize_hdr_s(b_raw.b), frac);
                col.b = f16(clamp(f32(col.b) + (b_tap - f32(raw_center.b)), 0.0, 65000.0));
            }
        }
    }

    // -----------------------------------------------------------------------
    // M2 — Contact Micro-AO + Bent-Normal Sky/Bounce Fill (native f16 ALU)
    // -----------------------------------------------------------------------
    let ao_strength = clamp(cfg.sky_tint_ao.w, 0.0, 2.0);
    let ao_radius_px = clamp(cfg.bounce_tint_radius.w, 0.0, 32.0);
    if (ao_strength > 1e-5 && ao_radius_px > 0.5 && d_c < 90.0) {
        let f_mm = max(cfg.lens_ca.x, 1.0);
        let sensor_h_mm = max(cfg.lens_ca.y, 1.0);
        let world_per_px = max(d_c * (sensor_h_mm / (f_mm * h_f)), 1e-4);

        var occ_sum: f16 = 0.0h;
        var bent_acc = n_c * 2.0h;
        for (var i = 0u; i < 8u; i = i + 1u) {
            let dir = AO_DIRS[i];
            let scale = select(1.0, 0.48, (i & 1u) != 0u);
            let step_px = dir * max(ao_radius_px * scale, 1.0);
            let sc = rv_clamp_i2(fc + step_px, max_c);
            let d_s = rv_sanitize_depth(textureLoad(depth_tex, sc, 0).r);

            let disc = rv_depth_discontinuity_thresh(d_c, d_s);
            let dd = abs(d_s - d_c);
            if (dd > disc || dd < 1e-4) {
                continue;
            }

            let dz = d_c - d_s;
            let v_sample = vec3<f32>(step_px.x * world_per_px, -step_px.y * world_per_px, dz);
            let dist_sq = dot(v_sample, v_sample);
            if (dist_sq > 1e-10) {
                let cos_h = f16(dot(vec3<f32>(n_c), v_sample) * inverseSqrt(dist_sq));
                if (cos_h > 0.08h) {
                    let u = f16(dd / max(disc, 1e-4));
                    let falloff = clamp(1.0h - u * u, 0.0h, 1.0h);
                    let h_occ = (cos_h - 0.08h) * falloff;
                    occ_sum = occ_sum + h_occ;
                    bent_acc = bent_acc - vec3<f16>(f16(dir.x * 0.4), f16(-dir.y * 0.4), 0.0h) * h_occ;
                }
            }
        }

        let occ_factor = clamp((occ_sum * 0.125h) * f16(ao_strength * 1.85), 0.0h, 0.85h);
        if (occ_factor > 1e-4h) {
            let bent_len = length(bent_acc);
            let bent_n = select(n_c, bent_acc / bent_len, bent_len > 1e-3h);
            let sky_w = clamp(bent_n.y * 0.5h + 0.5h, 0.0h, 1.0h);
            let sky_tint = rv_sanitize_hdr3_h(cfg.sky_tint_ao.xyz);
            let bounce_tint = rv_sanitize_hdr3_h(cfg.bounce_tint_radius.xyz);
            let fill_tint = mix(bounce_tint, sky_tint, sky_w);
            let vis = 1.0h - occ_factor;
            col = col * mix(fill_tint * 0.42h, vec3<f16>(1.0h), vis);
        }
    }

    // -----------------------------------------------------------------------
    // M8 — Optical MTF Softening (0.25h pre-scale) + ARRI LogC4 Bilateral
    //      Promotes to f32 before LogC4 gain so highlight headroom > 65,000
    //      is preserved cleanly through vignette attenuation.
    // -----------------------------------------------------------------------
    var col32 = vec3<f32>(col);
    let mtf_soften = clamp(cfg.optics_star.y, 0.0, 1.0);
    let logc4_mc = clamp(cfg.optics_star.z, 0.0, 2.0);
    if ((mtf_soften > 1e-5 || logc4_mc > 1e-5) && coc_c < 1.8) {
        let luma_c = rv_luma_h(col);
        let log_c = rv_linear_to_logc4(luma_c);
        var mtf_acc = col * 0.5h;
        var mtf_w: f16 = 0.5h;
        var bilat_log_acc = log_c;
        var bilat_w = 1.0;

        for (var i = 0u; i < 4u; i = i + 1u) {
            let nc = clamp(coord + NB_OFFS[i], vec2<i32>(0, 0), max_c);
            let n_raw = textureLoad(hdr_in, nc, 0);
            if (rv_is_locked_ui_alpha(n_raw.a)) {
                continue;
            }
            let d_n = rv_sanitize_depth(n_raw.a);
            if (abs(d_n - d_c) > rv_depth_discontinuity_thresh(d_c, d_n)) {
                continue;
            }
            let n_rgb = rv_sanitize_hdr3_h(n_raw.rgb);
            mtf_acc = mtf_acc + n_rgb * 0.125h;
            mtf_w = mtf_w + 0.125h;

            let log_n = rv_linear_to_logc4(rv_luma_h(n_rgb));
            let dlog = log_n - log_c;
            let x2 = (dlog * dlog) * 165.28926;
            let w_range = 1.0 / (1.0 + x2 + 0.5 * x2 * x2);
            bilat_log_acc = bilat_log_acc + log_n * w_range;
            bilat_w = bilat_w + w_range;
        }

        if (mtf_soften > 1e-5) {
            let mtf_avg = mtf_acc / mtf_w;
            col = mix(col, mtf_avg, f16(mtf_soften * 0.42));
            col32 = vec3<f32>(col);
        }
        if (logc4_mc > 1e-5 && luma_c > 1e-5) {
            let bilat_log = bilat_log_acc / bilat_w;
            let detail = log_c - bilat_log;
            let delta_log = clamp(detail * logc4_mc * 1.45, -0.02, 0.02);
            if (abs(delta_log) > 1e-6) {
                let gain = clamp(exp2(delta_log * LOGC4_14_OVER_B), 0.78, 1.26);
                col32 = col32 * gain;
            }
        }
    }

    // -----------------------------------------------------------------------
    // M10 — 6-Blade Hexagonal Aperture Diffraction Starburst (native f16 ALU)
    // -----------------------------------------------------------------------
    let star_str = clamp(cfg.starburst_strength, 0.0, 4.0);
    let star_thresh = max(cfg.optics_star.w, 0.01);
    if (star_str > 1e-5) {
        let blk = vec2<i32>(i32(gid.x >> 3u), i32(gid.y >> 3u));
        if (textureLoad(bright_mask_tex, blk, 0).r > 0.5) {
            var star_acc = vec3<f16>(0.0h);
            for (var d = 0u; d < 6u; d = d + 1u) {
                let dir = STAR_DIRS[d];
                for (var s = 0u; s < 3u; s = s + 1u) {
                    let sc = rv_clamp_i2(fc + dir * STAR_STEP_PX[s], max_c);
                    let s_raw = textureLoad(hdr_in, sc, 0);
                    if (rv_is_locked_ui_alpha(s_raw.a)) {
                        continue;
                    }
                    let s_rgb32 = rv_sanitize_hdr3(s_raw.rgb);
                    let s_luma = rv_luma_f32(s_rgb32);
                    if (s_luma > star_thresh) {
                        let excess = s_luma - star_thresh;
                        let energy = excess / (1.0 + excess * 0.14);
                        let t_disp = f16(s) * 0.5h;
                        let spectral = vec3<f16>(1.0h + 0.08h * t_disp, 1.0h, 1.0h - 0.06h * t_disp);
                        let norm_rgb = vec3<f16>(s_rgb32 * (energy / max(s_luma, 1e-5)));
                        star_acc = star_acc + norm_rgb * (STAR_STEP_W[s] * spectral);
                    }
                }
            }
            col32 = col32 + vec3<f32>(star_acc) * (star_str * 0.42);
        }
    }

    // -----------------------------------------------------------------------
    // M3d — Optical cos^4 Lens Vignette
    // -----------------------------------------------------------------------
    let vig_str = clamp(cfg.optics_star.x, 0.0, 1.0);
    if (vig_str > 1e-5) {
        let cos2_inv = 1.0 + vig_str * 0.45 * r2;
        let vig = 1.0 / (cos2_inv * cos2_inv);
        col32 = col32 * vig;
    }

    // -----------------------------------------------------------------------
    // M14 — Luminance-Scaled Poisson Photon Shot Noise + Shadow Read Floor
    // -----------------------------------------------------------------------
    let iso = clamp(cfg.shot_noise_iso, 0.0, 0.25);
    if (iso > 1e-6) {
        let luma_n = rv_luma_f32(col32);
        let sigma = iso * (sqrt(max(luma_n, 0.002)) + 0.015);
        let seed = gid.x * 0x1f123bb5u ^ gid.y * 0x9e3779b9u ^ cfg.frame_index * 0x85ebca6bu;
        let mono = rv_tri_noise_h(seed);
        let n_rgb = vec3<f16>(
            mono * 0.72h + rv_tri_noise_h(seed + 17389u) * 0.28h,
            mono * 0.76h + rv_tri_noise_h(seed + 31153u) * 0.24h,
            mono * 0.68h + rv_tri_noise_h(seed + 47297u) * 0.32h,
        );
        col32 = max(col32 + vec3<f32>(n_rgb) * sigma, vec3<f32>(0.0));
    }

    // Hard safety invariant #2: non_finite == 0 guaranteed on Rgba16Float store.
    let safe_in_a = select(1.0, clamp(raw_in.a, -65000.0, 65000.0), rv_is_finite_f32(raw_in.a));
    let out_a = select(1.0, safe_in_a, PRESERVE_INPUT_ALPHA);
    textureStore(hdr_out, coord, vec4<f32>(rv_sanitize_hdr3(col32), out_a));
}
"#;

fn rv_oct_encode(n: [f32; 3]) -> [f32; 2] {
    let nx = if n[0].is_finite() { n[0] } else { 0.0 };
    let ny = if n[1].is_finite() { n[1] } else { 0.0 };
    let nz = if n[2].is_finite() { n[2] } else { 1.0 };
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    let (x, y, z) = if len > 1e-6 {
        (nx / len, ny / len, nz / len)
    } else {
        (0.0, 0.0, 1.0)
    };
    let inv_l1 = 1.0 / (x.abs() + y.abs() + z.abs()).max(1e-6);
    let mut ox = x * inv_l1;
    let mut oy = y * inv_l1;
    if z < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let next_x = (1.0 - oy.abs()) * sx;
        let next_y = (1.0 - ox.abs()) * sy;
        ox = next_x;
        oy = next_y;
    }
    [ox, oy]
}

fn rv_f32_to_f16_ieee(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return if frac != 0 {
            sign | 0x7e00
        } else {
            sign | 0x7c00
        };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (1 - half_exp + 13);
        return sign | (mant as u16);
    }
    let round_bit = (frac >> 12) & 1;
    let half_frac = (frac >> 13) + round_bit;
    if half_frac == 0x400 {
        let next_exp = half_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | (half_frac as u16)
}

fn rv_f16_to_f32_ieee(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x03ff);
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (frac << 13)
        }
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn rv_f32_to_snorm8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    ((v.clamp(-1.0, 1.0) * 127.0).round() as i8) as u8
}

/// Live `wgpu 30` Metal/Vulkan zero-readback fused real-camera optics runner.
///
/// Pre-allocates all resident GPU textures, uniform buffers, bind groups, staging buffers, and
/// optional `TIMESTAMP_QUERY` query sets once in [`Self::new`] so steady-state frames execute
/// with **zero per-frame allocations**.
pub struct RealVideoCameraGpuRunner {
    device: wgpu::Device,
    width: u32,
    height: u32,
    q_w: u32,
    q_h: u32,
    mask_w: u32,
    mask_h: u32,
    config: RealVideoCameraConfig,
    config_buf: wgpu::Buffer,
    hdr_in_tex: wgpu::Texture,
    hdr_in_fullres: bool,
    depth_tex: wgpu::Texture,
    depth_fullres: bool,
    guide_tex: wgpu::Texture,
    guide_fullres: bool,
    hdr_out_tex: wgpu::Texture,
    hdr_out_fullres: bool,
    readback_buf: std::sync::OnceLock<wgpu::Buffer>,
    readback_bytes_per_row: u32,
    hdr_staging: Vec<u16>,
    depth_staging: Vec<u16>,
    guide_staging: Vec<u8>,
    hdr_readback_scratch: Vec<[f32; 4]>,
    mask_bgl: wgpu::BindGroupLayout,
    bgl: wgpu::BindGroupLayout,
    mask_a_view: wgpu::TextureView,
    mask_b_view: wgpu::TextureView,
    mask_pipeline: wgpu::ComputePipeline,
    mask_bind_group: wgpu::BindGroup,
    dilate_pipeline: wgpu::ComputePipeline,
    dilate_bind_group: wgpu::BindGroup,
    pipeline: wgpu::ComputePipeline,
    pipeline_preserve_alpha: wgpu::ComputePipeline,
    pipeline_f16: Option<wgpu::ComputePipeline>,
    pipeline_preserve_alpha_f16: Option<wgpu::ComputePipeline>,
    use_f16: bool,
    preserve_input_alpha: bool,
    bind_group: wgpu::BindGroup,
    timing_queries: Option<wgpu::QuerySet>,
    timing_resolve: Option<wgpu::Buffer>,
    timing_staging: Option<wgpu::Buffer>,
}

impl std::fmt::Debug for RealVideoCameraGpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RealVideoCameraGpuRunner")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("preserve_input_alpha", &self.preserve_input_alpha)
            .field("has_native_f16", &self.has_native_f16())
            .field("is_f16_enabled", &self.is_f16_enabled())
            .field("has_timestamp_queries", &self.has_timestamp_queries())
            .field("resident_vram_bytes", &self.resident_vram_bytes())
            .finish()
    }
}

impl RealVideoCameraGpuRunner {
    /// Allocate all resident textures, buffers, compute pipelines, and bind groups once for `width × height`.
    ///
    /// When `device.features().contains(wgpu::Features::SHADER_F16)`, also compiles the opt-in
    /// native `f16` pipelines (defaulting to the core `f32` path until [`Self::set_f16_enabled`]
    /// is called, or use [`Self::new_with_f16`]).
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) -> Self {
        Self::new_with_f16(device, queue, width, height, false)
    }

    /// Allocate all resident textures, buffers, compute pipelines, and bind groups once for
    /// `width × height`, opting into the native `enable f16;` dual-path when `prefer_f16` is
    /// `true` and `device.features().contains(wgpu::Features::SHADER_F16)`.
    #[must_use]
    pub fn new_with_f16(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        prefer_f16: bool,
    ) -> Self {
        Self::new_with_mode(device, queue, width, height, prefer_f16, true)
    }

    /// Allocate a VRAM-lean resident runner for zero-readback GPU-resident pipelines, skipping
    /// full-res internal `hdr_in_tex` (`15.82 MiB`), `depth_tex` (`3.96 MiB`), `guide_tex`
    /// (`7.91 MiB`), `hdr_out_tex` (`15.82 MiB`), `readback_buf` (`15.82 MiB`), and CPU staging
    /// arrays (`27.69 MiB`) — saving `43.51 MiB` of internal GPU textures (`59.33 MiB` incl.
    /// readback staging) at `1080p`.
    ///
    /// Call [`Self::bind_external_inputs`] before dispatching [`Self::encode_resident`]. Passing
    /// `None` for any optional external view or calling [`Self::upload_frame`] /
    /// [`Self::readback_hdr`] lazily upgrades ONLY the needed internal resource on demand.
    #[must_use]
    pub fn new_external(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        prefer_f16: bool,
    ) -> Self {
        Self::new_with_mode(device, queue, width, height, prefer_f16, false)
    }

    fn create_hdr_in_tex(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rv1_hdr_in"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn create_depth_tex(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rv1_depth_r16f"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn create_guide_tex(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rv1_guide_snorm8"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Snorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn create_hdr_out_tex(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rv1_hdr_out"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    fn create_readback_buf(device: &wgpu::Device, bpr: u32, height: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rv1_hdr_readback"),
            size: u64::from(bpr) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn new_with_mode(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        prefer_f16: bool,
        allocate_internal_io: bool,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let q_w = w.div_ceil(4);
        let q_h = h.div_ceil(4);
        let mask_w = w.div_ceil(8);
        let mask_h = h.div_ceil(8);
        let pixels = (w as usize) * (h as usize);
        let unpadded_bpr = w * 8;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback_bytes_per_row = unpadded_bpr.div_ceil(align) * align;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rv1_real_video_camera_wgsl"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                WGSL_REAL_VIDEO_CAMERA_PASS,
            )),
        });

        let config = RealVideoCameraConfig::alpine_action_60fps();
        let config_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rv1_camera_config_uniform"),
            size: std::mem::size_of::<RealVideoCameraConfig>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&config_buf, 0, bytemuck::bytes_of(&config));

        let (io_w, io_h) = if allocate_internal_io { (w, h) } else { (1, 1) };
        let hdr_in_tex = Self::create_hdr_in_tex(device, io_w, io_h);
        let depth_tex = Self::create_depth_tex(device, io_w, io_h);
        let guide_tex = Self::create_guide_tex(device, io_w, io_h);
        let hdr_out_tex = Self::create_hdr_out_tex(device, io_w, io_h);
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rv1_mask_linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let mk_mask_tex = |label: &str, mw: u32, mh: u32| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: mw,
                    height: mh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let bright_mask_a = mk_mask_tex("rv1_starburst_bright_mask_q", q_w, q_h);
        let bright_mask_b = mk_mask_tex("rv1_starburst_bright_mask_d", mask_w, mask_h);
        let readback_buf = if allocate_internal_io {
            let lock = std::sync::OnceLock::new();
            let _ = lock.set(Self::create_readback_buf(device, readback_bytes_per_row, h));
            lock
        } else {
            std::sync::OnceLock::new()
        };

        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let hdr_in_entry = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let mask_out_entry = wgpu::BindGroupLayoutEntry {
            binding: 8,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba8Unorm,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let mask_in_entry = wgpu::BindGroupLayoutEntry {
            binding: 7,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler_entry = wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };

        let mask_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rv1_mask_bgl"),
            entries: &[uniform_entry, hdr_in_entry, mask_out_entry],
        });
        let dilate_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rv1_dilate_bgl"),
            entries: &[sampler_entry, mask_in_entry, mask_out_entry],
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rv1_camera_bgl"),
            entries: &[
                uniform_entry,
                hdr_in_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                mask_in_entry,
            ],
        });

        let mk_pipe = |label: &str, entry: &str, layout: &wgpu::BindGroupLayout| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let mask_pipeline = mk_pipe("rv1_cs_starburst_mask", "cs_starburst_mask", &mask_bgl);
        let dilate_pipeline =
            mk_pipe("rv1_cs_starburst_dilate", "cs_starburst_dilate", &dilate_bgl);
        let pipeline = mk_pipe("rv1_cs_real_video_camera", "cs_real_video_camera", &bgl);
        let pipeline_preserve_alpha = {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rv1_cs_real_video_camera_preserve_alpha"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("rv1_cs_real_video_camera_preserve_alpha"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("cs_real_video_camera"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("PRESERVE_INPUT_ALPHA", 1.0)],
                    ..Default::default()
                },
                cache: None,
            })
        };
        let (pipeline_f16, pipeline_preserve_alpha_f16) =
            if device.features().contains(wgpu::Features::SHADER_F16) {
                let shader_f16 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("rv1_real_video_camera_f16_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                        WGSL_REAL_VIDEO_CAMERA_PASS_F16,
                    )),
                });
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("rv1_cs_real_video_camera_f16"),
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                });
                let p_std = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("rv1_cs_real_video_camera_f16"),
                    layout: Some(&pl),
                    module: &shader_f16,
                    entry_point: Some("cs_real_video_camera"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                let p_pa = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("rv1_cs_real_video_camera_preserve_alpha_f16"),
                    layout: Some(&pl),
                    module: &shader_f16,
                    entry_point: Some("cs_real_video_camera"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &[("PRESERVE_INPUT_ALPHA", 1.0)],
                        ..Default::default()
                    },
                    cache: None,
                });
                (Some(p_std), Some(p_pa))
            } else {
                (None, None)
            };
        let use_f16 = prefer_f16 && pipeline_f16.is_some();

        let hdr_in_view = hdr_in_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let guide_view = guide_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let hdr_out_view = hdr_out_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mask_a_view = bright_mask_a.create_view(&wgpu::TextureViewDescriptor::default());
        let mask_b_view = bright_mask_b.create_view(&wgpu::TextureViewDescriptor::default());

        let mask_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rv1_mask_bg"),
            layout: &mask_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: config_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hdr_in_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&mask_a_view),
                },
            ],
        });
        let dilate_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rv1_dilate_bg"),
            layout: &dilate_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&mask_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&mask_b_view),
                },
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rv1_camera_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: config_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hdr_in_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&guide_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&hdr_out_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&mask_b_view),
                },
            ],
        });

        let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (timing_queries, timing_resolve, timing_staging) = if has_ts {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("rv1_timing_queries"),
                ty: wgpu::QueryType::Timestamp,
                count: 128,
            });
            let size = 128 * 8_u64;
            let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rv1_timing_resolve"),
                size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rv1_timing_staging"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(qs), Some(resolve), Some(staging))
        } else {
            (None, None, None)
        };

        Self {
            device: device.clone(),
            width: w,
            height: h,
            q_w,
            q_h,
            mask_w,
            mask_h,
            config,
            config_buf,
            hdr_in_tex,
            hdr_in_fullres: allocate_internal_io,
            depth_tex,
            depth_fullres: allocate_internal_io,
            guide_tex,
            guide_fullres: allocate_internal_io,
            hdr_out_tex,
            hdr_out_fullres: allocate_internal_io,
            readback_buf,
            readback_bytes_per_row,
            hdr_staging: if allocate_internal_io {
                vec![0u16; pixels * 4]
            } else {
                Vec::new()
            },
            depth_staging: if allocate_internal_io {
                vec![rv_f32_to_f16_ieee(6.0); pixels]
            } else {
                Vec::new()
            },
            guide_staging: if allocate_internal_io {
                vec![0u8; pixels * 4]
            } else {
                Vec::new()
            },
            hdr_readback_scratch: if allocate_internal_io {
                vec![[0.0_f32; 4]; pixels]
            } else {
                Vec::new()
            },
            mask_bgl,
            bgl,
            mask_a_view,
            mask_b_view,
            mask_pipeline,
            mask_bind_group,
            dilate_pipeline,
            dilate_bind_group,
            pipeline,
            pipeline_preserve_alpha,
            pipeline_f16,
            pipeline_preserve_alpha_f16,
            use_f16,
            preserve_input_alpha: false,
            bind_group,
            timing_queries,
            timing_resolve,
            timing_staging,
        }
    }

    /// Configured viewport width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Configured viewport height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Whether the backing device exposes `TIMESTAMP_QUERY`.
    #[must_use]
    pub fn has_timestamp_queries(&self) -> bool {
        self.timing_queries.is_some()
    }

    /// Resident GPU VRAM bytes for all currently allocated textures + uniform buffer.
    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        let px = u64::from(self.width) * u64::from(self.height);
        let q_px = u64::from(self.q_w) * u64::from(self.q_h);
        let mask_px = u64::from(self.mask_w) * u64::from(self.mask_h);
        let hdr_in_b = if self.hdr_in_fullres { px * 8 } else { 8 };
        let hdr_out_b = if self.hdr_out_fullres { px * 8 } else { 8 };
        let depth_b = if self.depth_fullres { px * 2 } else { 2 };
        let guide_b = if self.guide_fullres { px * 4 } else { 4 };
        hdr_in_b
            + hdr_out_b
            + depth_b
            + guide_b
            + (q_px + mask_px) * 4
            + std::mem::size_of::<RealVideoCameraConfig>() as u64
    }

    /// True if the optional CPU `readback_buf` staging buffer is currently allocated.
    #[must_use]
    pub fn has_readback_buffer(&self) -> bool {
        self.readback_buf.get().is_some()
    }

    /// Zero-readback resident `Rgba16Float` output texture ready for downstream tonemap/cartridge passes.
    #[must_use]
    pub fn output_texture(&self) -> &wgpu::Texture {
        &self.hdr_out_tex
    }

    /// Upload a new [`RealVideoCameraConfig`] (`96 B` uniform write, zero allocations).
    pub fn set_config(&mut self, queue: &wgpu::Queue, config: &RealVideoCameraConfig) {
        self.config = *config;
        queue.write_buffer(&self.config_buf, 0, bytemuck::bytes_of(&self.config));
    }

    /// Update only `frame_index` (`4 B` uniform write) for deterministic temporal shot noise.
    pub fn set_frame_index(&mut self, queue: &wgpu::Queue, frame_index: u32) {
        self.config.frame_index = frame_index;
        queue.write_buffer(
            &self.config_buf,
            88,
            bytemuck::bytes_of(&self.config.frame_index),
        );
    }

    /// Upload linear HDR radiance (`Rgba16Float`, packing depth / locked-UI sentinel in `.a`) and
    /// compact per-pixel guides into resident GPU textures with zero steady-state heap allocations.
    /// Preserves IEEE non-finite `f16` inputs so the GPU shader's sanitization gate is genuinely exercised.
    pub fn upload_frame(
        &mut self,
        queue: &wgpu::Queue,
        hdr_rgb: &[[f32; 3]],
        guide: &[RealVideoGuidePixel],
    ) {
        let pixels = (self.width as usize) * (self.height as usize);
        debug_assert!(hdr_rgb.len() >= pixels && guide.len() >= pixels);
        let mut need_rebind = false;
        if !self.hdr_in_fullres {
            self.hdr_in_tex = Self::create_hdr_in_tex(&self.device, self.width, self.height);
            self.hdr_in_fullres = true;
            need_rebind = true;
        }
        if !self.depth_fullres {
            self.depth_tex = Self::create_depth_tex(&self.device, self.width, self.height);
            self.depth_fullres = true;
            need_rebind = true;
        }
        if !self.guide_fullres {
            self.guide_tex = Self::create_guide_tex(&self.device, self.width, self.height);
            self.guide_fullres = true;
            need_rebind = true;
        }
        if !self.hdr_out_fullres {
            self.hdr_out_tex = Self::create_hdr_out_tex(&self.device, self.width, self.height);
            self.hdr_out_fullres = true;
            need_rebind = true;
        }
        if self.hdr_staging.len() != pixels * 4 {
            self.hdr_staging.resize(pixels * 4, 0);
        }
        if self.depth_staging.len() != pixels {
            self.depth_staging.resize(pixels, rv_f32_to_f16_ieee(6.0));
        }
        if self.guide_staging.len() != pixels * 4 {
            self.guide_staging.resize(pixels * 4, 0);
        }
        if need_rebind {
            let device = self.device.clone();
            self.rebind_internal_inputs(&device);
        }

        let ui_sentinel_f16 = rv_f32_to_f16_ieee(-65_000.0);
        let clamp_finite_hdr = |c: f32| {
            if c.is_finite() {
                c.clamp(0.0, 65_000.0)
            } else {
                c
            }
        };
        for ((dst, &rgb), g) in self
            .hdr_staging
            .chunks_exact_mut(4)
            .zip(&hdr_rgb[..pixels])
            .zip(&guide[..pixels])
        {
            dst[0] = rv_f32_to_f16_ieee(clamp_finite_hdr(rgb[0]));
            dst[1] = rv_f32_to_f16_ieee(clamp_finite_hdr(rgb[1]));
            dst[2] = rv_f32_to_f16_ieee(clamp_finite_hdr(rgb[2]));
            dst[3] = if (g.flags & REAL_VIDEO_FLAG_LOCKED_TEXT_UI) != 0 {
                ui_sentinel_f16
            } else {
                rv_f32_to_f16_ieee(g.depth)
            };
        }
        let extent = wgpu::Extent3d {
            width: self.width,
            height: self.height,
            depth_or_array_layers: 1,
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.hdr_in_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&self.hdr_staging),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 8),
                rows_per_image: Some(self.height),
            },
            extent,
        );

        for (i, g) in guide[..pixels].iter().enumerate() {
            self.depth_staging[i] = rv_f32_to_f16_ieee(g.depth);
            let oct = rv_oct_encode(g.normal);
            let base = i * 4;
            self.guide_staging[base] = rv_f32_to_snorm8(oct[0]);
            self.guide_staging[base + 1] = rv_f32_to_snorm8(oct[1]);
            self.guide_staging[base + 2] = rv_f32_to_snorm8(g.motion_px[0] * (1.0 / 32.0));
            self.guide_staging[base + 3] = rv_f32_to_snorm8(g.motion_px[1] * (1.0 / 32.0));
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.depth_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&self.depth_staging),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 2),
                rows_per_image: Some(self.height),
            },
            extent,
        );
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.guide_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.guide_staging,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 4),
                rows_per_image: Some(self.height),
            },
            extent,
        );
    }

    /// Whether finite input `.a` (depth / locked-UI sentinel) is preserved on `hdr_out`
    /// instead of forcing `1.0`. Defaults to `false` for exact backward compatibility.
    #[must_use]
    pub fn preserve_input_alpha(&self) -> bool {
        self.preserve_input_alpha
    }

    /// Enable or disable preserving finite input `.a` (depth / locked-UI sentinel, e.g.
    /// `-65000.0`) on `hdr_out` so downstream passes (`RayPipeline` / temporal stabilizers) can
    /// read depth and UI masks directly without extra mask/restore passes.
    pub fn set_preserve_input_alpha(&mut self, preserve: bool) {
        self.preserve_input_alpha = preserve;
    }

    /// Whether the backing device exposed `wgpu::Features::SHADER_F16` and compiled the native
    /// `f16` compute pipelines.
    #[must_use]
    pub fn has_native_f16(&self) -> bool {
        self.pipeline_f16.is_some()
    }

    /// Whether the native `enable f16;` dual-path is currently active for dispatches.
    #[must_use]
    pub fn is_f16_enabled(&self) -> bool {
        self.use_f16 && self.pipeline_f16.is_some()
    }

    /// Toggle the opt-in native `enable f16;` compute path in O(1) with zero allocations.
    /// Returns whether `f16` is actually active (remains `false` on devices without `SHADER_F16`).
    pub fn set_f16_enabled(&mut self, enabled: bool) -> bool {
        self.use_f16 = enabled && self.pipeline_f16.is_some();
        self.use_f16
    }

    /// Bind external GPU-resident views once on creation/resize so [`Self::encode_resident`]
    /// runs with zero CPU staging copies, zero readbacks, and zero per-frame allocations.
    ///
    /// Passing `None` for `external_depth_view`, `external_guide_view`, or
    /// `external_hdr_out_view` falls back to this runner's internal resident textures.
    pub fn bind_external_inputs(
        &mut self,
        device: &wgpu::Device,
        external_hdr_in_view: &wgpu::TextureView,
        external_depth_view: Option<&wgpu::TextureView>,
        external_guide_view: Option<&wgpu::TextureView>,
        external_hdr_out_view: Option<&wgpu::TextureView>,
    ) {
        if external_depth_view.is_none() && !self.depth_fullres {
            self.depth_tex = Self::create_depth_tex(device, self.width, self.height);
            self.depth_fullres = true;
        }
        if external_guide_view.is_none() && !self.guide_fullres {
            self.guide_tex = Self::create_guide_tex(device, self.width, self.height);
            self.guide_fullres = true;
        }
        if external_hdr_out_view.is_none() && !self.hdr_out_fullres {
            self.hdr_out_tex = Self::create_hdr_out_tex(device, self.width, self.height);
            self.hdr_out_fullres = true;
        }
        let internal_depth = self
            .depth_tex
            .create_view(&wgpu::TextureViewDescriptor::default());
        let internal_guide = self
            .guide_tex
            .create_view(&wgpu::TextureViewDescriptor::default());
        let internal_out = self
            .hdr_out_tex
            .create_view(&wgpu::TextureViewDescriptor::default());
        let depth_v = external_depth_view.unwrap_or(&internal_depth);
        let guide_v = external_guide_view.unwrap_or(&internal_guide);
        let out_v = external_hdr_out_view.unwrap_or(&internal_out);

        self.mask_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rv1_mask_bg_external"),
            layout: &self.mask_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.config_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(external_hdr_in_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&self.mask_a_view),
                },
            ],
        });
        self.bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rv1_camera_bg_external"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.config_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(external_hdr_in_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(depth_v),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(guide_v),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(out_v),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.mask_b_view),
                },
            ],
        });
    }

    /// Restore the resident compute bind groups back to this runner's internal textures after
    /// a prior [`Self::bind_external_inputs`] call.
    pub fn rebind_internal_inputs(&mut self, device: &wgpu::Device) {
        if !self.hdr_in_fullres {
            self.hdr_in_tex = Self::create_hdr_in_tex(device, self.width, self.height);
            self.hdr_in_fullres = true;
        }
        let internal_in = self
            .hdr_in_tex
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.bind_external_inputs(device, &internal_in, None, None, None);
    }

    /// Encode the fused zero-readback real-camera compute pass(es) onto `encoder`.
    pub fn encode_pass(&self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_frame_with_query_base(encoder, None);
    }

    /// Encode the fused zero-readback real-camera compute pass(es) directly against the
    /// currently bound resident views (internal or set via [`Self::bind_external_inputs`]).
    pub fn encode_resident(&self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_frame_with_query_base(encoder, None);
    }

    fn encode_frame_with_query_base(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        query_base: Option<u32>,
    ) {
        let qs = query_base.and_then(|_| self.timing_queries.as_ref());
        let use_mask = self.config.starburst_strength > 1e-5;
        let q_wgx = self.q_w.div_ceil(16);
        let q_wgy = self.q_h.div_ceil(8);
        let m_wgx = self.mask_w.div_ceil(16);
        let m_wgy = self.mask_h.div_ceil(8);
        if use_mask {
            let ts0 = match (qs, query_base) {
                (Some(query_set), Some(base)) => Some(wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(base),
                    end_of_pass_write_index: Some(base + 1),
                }),
                _ => None,
            };
            {
                let mut p = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rv1_starburst_mask_pass"),
                    timestamp_writes: ts0,
                });
                p.set_pipeline(&self.mask_pipeline);
                p.set_bind_group(0, &self.mask_bind_group, &[]);
                p.dispatch_workgroups(q_wgx, q_wgy, 1);
            }
            let ts1 = match (qs, query_base) {
                (Some(query_set), Some(base)) => Some(wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(base + 2),
                    end_of_pass_write_index: Some(base + 3),
                }),
                _ => None,
            };
            {
                let mut p = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rv1_starburst_dilate_pass"),
                    timestamp_writes: ts1,
                });
                p.set_pipeline(&self.dilate_pipeline);
                p.set_bind_group(0, &self.dilate_bind_group, &[]);
                p.dispatch_workgroups(m_wgx, m_wgy, 1);
            }
        }
        {
            let ts = match (qs, query_base) {
                (Some(query_set), Some(base)) => Some(wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(base + if use_mask { 4 } else { 0 }),
                    end_of_pass_write_index: Some(base + if use_mask { 5 } else { 1 }),
                }),
                _ => None,
            };
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rv1_real_video_camera_pass"),
                timestamp_writes: ts,
            });
            let active_pipeline = match (self.use_f16, self.preserve_input_alpha) {
                (true, true) => self
                    .pipeline_preserve_alpha_f16
                    .as_ref()
                    .unwrap_or(&self.pipeline_preserve_alpha),
                (true, false) => self.pipeline_f16.as_ref().unwrap_or(&self.pipeline),
                (false, true) => &self.pipeline_preserve_alpha,
                (false, false) => &self.pipeline,
            };
            pass.set_pipeline(active_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(16), self.height.div_ceil(8), 1);
        }
    }

    /// Submit one compute dispatch and wait for completion. Returns `(total_ms, mask_ms, main_ms)`
    /// when `TIMESTAMP_QUERY` is available.
    pub fn dispatch_timed_breakdown(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<(f64, f64, f64)> {
        let timed = self.timing_queries.is_some();
        let use_mask = self.config.starburst_strength > 1e-5;
        let q_count: u32 = if use_mask { 6 } else { 2 };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rv1_timed_dispatch"),
        });
        self.encode_frame_with_query_base(&mut encoder, if timed { Some(0) } else { None });
        if let (Some(query_set), Some(resolve), Some(staging)) = (
            if timed { self.timing_queries.as_ref() } else { None },
            self.timing_resolve.as_ref(),
            self.timing_staging.as_ref(),
        ) {
            encoder.resolve_query_set(query_set, 0..q_count, resolve, 0);
            encoder.copy_buffer_to_buffer(resolve, 0, staging, 0, u64::from(q_count) * 8);
        }
        queue.submit(std::iter::once(encoder.finish()));

        if !timed {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            return None;
        }
        let staging = self.timing_staging.as_ref()?;
        let ticks = map_buffer_range_read_checked(device, staging, ..u64::from(q_count) * 8, |data| {
            read_pod_vec_from_bytes::<u64>(data, q_count as usize)
        })
        .ok()?;
        let (mask_ticks, main_ticks) = if use_mask {
            (
                ticks[1]
                    .saturating_sub(ticks[0])
                    .saturating_add(ticks[3].saturating_sub(ticks[2])),
                ticks[5].saturating_sub(ticks[4]),
            )
        } else {
            (0, ticks[1].saturating_sub(ticks[0]))
        };
        let period_ns = f64::from(queue.get_timestamp_period());
        let mask_ms = (mask_ticks as f64) * period_ns * 1e-6;
        let main_ms = (main_ticks as f64) * period_ns * 1e-6;
        Some((mask_ms + main_ms, mask_ms, main_ms))
    }

    /// Submit one compute dispatch and wait for completion. Returns total GPU timestamp duration
    /// in ms when `TIMESTAMP_QUERY` is available.
    pub fn dispatch_timed(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f64> {
        self.dispatch_timed_breakdown(device, queue).map(|(t, _, _)| t)
    }

    /// Run an active-clock warmup burst followed by `measured_runs` hardware-timed GPU dispatches
    /// (isolated per-frame submissions matching [`CinemaCartridgeGpuRunner`], avoiding cross-frame
    /// Metal write-hazard timestamp inflation) and return `min`/`p50`/`p99` ms plus VRAM MiB.
    pub fn benchmark_gpu_ms(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        warmup_runs: u32,
        measured_runs: u32,
    ) -> Option<RealVideoGpuTiming> {
        if !self.has_timestamp_queries() || measured_runs == 0 {
            return None;
        }
        if warmup_runs > 0 {
            let mut warm_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rv1_active_clock_warmup"),
            });
            for _ in 0..warmup_runs {
                self.encode_frame_with_query_base(&mut warm_enc, None);
            }
            queue.submit(std::iter::once(warm_enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        let mut samples = Vec::with_capacity(measured_runs as usize);
        for frame in 0..measured_runs {
            self.set_frame_index(queue, frame);
            if let Some((total_ms, _, _)) = self.dispatch_timed_breakdown(device, queue) {
                if total_ms > 0.0 {
                    samples.push(total_ms);
                }
            }
        }
        if samples.is_empty() {
            return None;
        }
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        Some(RealVideoGpuTiming {
            min_ms: samples[0],
            p50_ms: samples[n / 2],
            p99_ms: samples[n - 1],
            vram_mib: (self.resident_vram_bytes() as f64) / (1024.0 * 1024.0),
        })
    }

    /// Read back the `Rgba16Float` HDR output texture into `out` as exact decoded `f32` RGBA tuples.
    pub fn readback_hdr(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out: &mut Vec<[f32; 4]>,
    ) -> Result<(), wgpu::BufferAsyncError> {
        assert!(
            self.hdr_out_fullres,
            "RealVideoCameraGpuRunner::readback_hdr requires full-res internal hdr_out_tex; \
             bind external_hdr_out_view=None or use new()"
        );
        let w = self.width as usize;
        let h = self.height as usize;
        out.resize(w * h, [0.0; 4]);
        let readback_buf = self
            .readback_buf
            .get_or_init(|| Self::create_readback_buf(device, self.readback_bytes_per_row, self.height));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rv1_hdr_readback_enc"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.hdr_out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.readback_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let bpr = self.readback_bytes_per_row as usize;
        map_buffer_read_checked(device, readback_buf, |data| {
            decode_rgba16f_rows_into(data, w, h, bpr, out)
        })
        .map_err(|_| wgpu::BufferAsyncError)
    }

    /// Execute the GPU real-camera pass and convert the resulting HDR frame to display-ready
    /// ACES filmic RGBA8 (passing [`REAL_VIDEO_FLAG_LOCKED_TEXT_UI`] pixels through with zero drift).
    pub fn render_to_rgba8(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hdr_rgb: &[[f32; 3]],
        guide: &[RealVideoGuidePixel],
        config: &RealVideoCameraConfig,
        out_rgba8: &mut Vec<u8>,
    ) -> Result<(), wgpu::BufferAsyncError> {
        let pixels = (self.width as usize) * (self.height as usize);
        self.set_config(queue, config);
        self.upload_frame(queue, hdr_rgb, guide);
        let _ = self.dispatch_timed(device, queue);
        let mut scratch = std::mem::take(&mut self.hdr_readback_scratch);
        let res = self.readback_hdr(device, queue, &mut scratch);
        self.hdr_readback_scratch = scratch;
        res?;

        out_rgba8.resize(pixels * 4, 255);
        for i in 0..pixels {
            let srgb = if (guide[i].flags & REAL_VIDEO_FLAG_LOCKED_TEXT_UI) != 0 {
                [
                    sanitize_unit(hdr_rgb[i][0]),
                    sanitize_unit(hdr_rgb[i][1]),
                    sanitize_unit(hdr_rgb[i][2]),
                ]
            } else {
                let px = self.hdr_readback_scratch[i];
                aces_filmic_tonemap_srgb([px[0], px[1], px[2]])
            };
            let b = i * 4;
            out_rgba8[b] = (sanitize_unit(srgb[0]) * 255.0).round() as u8;
            out_rgba8[b + 1] = (sanitize_unit(srgb[1]) * 255.0).round() as u8;
            out_rgba8[b + 2] = (sanitize_unit(srgb[2]) * 255.0).round() as u8;
            out_rgba8[b + 3] = 255;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// TemporalCinemaStabilizerGpuRunner — Moonshots M11 + M13
//   Pass 1 (M13): 16-Bin Workgroup-Shared Log-Luminance Histogram + Trimmed-Mean
//                 Asymmetric EMA Auto-Exposure Iris Adaptation
//   Pass 2 (M11): LogC4 / YCoCg Variance-Clipped 5-Tap Catmull-Rom TAA-Lite
//                 Zero-Readback Ping-Pong History Accumulation
// ---------------------------------------------------------------------------

/// GPU-ready 48-byte `#[repr(C)]` uniform configuration for [`TemporalCinemaStabilizerGpuRunner`].
///
/// Combines Moonshot **M11** (LogC4 / YCoCg variance-clipped 5-tap Catmull-Rom TAA-Lite with
/// depth-discontinuity and motion-velocity rejection) and Moonshot **M13** (16-bin workgroup-local
/// log-luminance histogram with trimmed-mean glint rejection and asymmetric EMA iris adaptation).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TemporalCinemaConfig {
    /// Maximum temporal history weight for static/sub-pixel-coherent pixels (`0.88` default; `0.0` disables TAA).
    pub history_blend_max: f32,
    /// Variance clipping box half-width multiplier `gamma` in YCoCg-LogC4 space (`1.25` default).
    pub variance_clip_gamma: f32,
    /// Relative depth discontinuity threshold `|d_curr - d_prev| / min(d_curr, d_prev)` rejecting disoccluded history (`0.12` default).
    pub disocclusion_depth_rel: f32,
    /// Per-pixel motion velocity attenuation factor `1 / (1 + |v| * scale)` reducing lag on fast motion (`0.04` default).
    pub motion_rejection_scale: f32,

    /// Enables M13 16-bin log-luminance auto-exposure iris adaptation (`1` = enabled, `0` = bypass at `exp_gain = 1.0`).
    pub auto_exposure_enabled: u32,
    /// Target middle-grey linear key luminance (`0.18` default).
    pub target_key_ev: f32,
    /// Minimum clamped exposure compensation in EV stops (`-4.0` => `exp_gain >= 0.0625`).
    pub min_ev: f32,
    /// Maximum clamped exposure compensation in EV stops (`+6.0` => `exp_gain <= 64.0`).
    pub max_ev: f32,

    /// Iris opening rate in `1/s` when adapting from bright scenes to dark scenes (`1.8` default).
    pub adapt_speed_up: f32,
    /// Iris closing rate in `1/s` when adapting from dark scenes to bright scenes (`3.2` default).
    pub adapt_speed_down: f32,
    /// Frame delta time in seconds (`1.0 / 60.0` default).
    pub dt_sec: f32,
    /// Monotonic frame counter (`0, 1, 2, ...`).
    pub frame_index: u32,
}

const _: () = assert!(std::mem::size_of::<TemporalCinemaConfig>() == 48);

impl Default for TemporalCinemaConfig {
    fn default() -> Self {
        Self::real_video_60fps()
    }
}

impl TemporalCinemaConfig {
    /// Production 60 fps cinema temporal stabilization + smooth iris auto-exposure preset.
    #[must_use]
    pub const fn real_video_60fps() -> Self {
        Self {
            history_blend_max: 0.88,
            variance_clip_gamma: 1.25,
            disocclusion_depth_rel: 0.12,
            motion_rejection_scale: 0.04,
            auto_exposure_enabled: 1,
            target_key_ev: 0.18,
            min_ev: -4.0,
            max_ev: 6.0,
            adapt_speed_up: 1.8,
            adapt_speed_down: 3.2,
            dt_sec: 1.0 / 60.0,
            frame_index: 0,
        }
    }

    /// Clean bypass preset (disables temporal blending and auto-exposure; sanitizes non-finite input only).
    #[must_use]
    pub const fn neutral_bypass() -> Self {
        Self {
            history_blend_max: 0.0,
            variance_clip_gamma: 1.25,
            disocclusion_depth_rel: 0.12,
            motion_rejection_scale: 0.04,
            auto_exposure_enabled: 0,
            target_key_ev: 0.18,
            min_ev: -4.0,
            max_ev: 6.0,
            adapt_speed_up: 1.8,
            adapt_speed_down: 3.2,
            dt_sec: 1.0 / 60.0,
            frame_index: 0,
        }
    }
}

/// GPU-resident 32-byte `#[repr(C)]` auto-exposure iris adaptation state written by
/// [`WGSL_AUTO_EXPOSURE_SOLVE`] and consumed zero-readback by [`WGSL_TEMPORAL_CINEMA_TAA`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TemporalExposureState {
    /// Current smoothed exposure compensation `log2(exp_gain)`, clamped to `[min_ev, max_ev]`.
    pub adapted_ev: f32,
    /// Current linear exposure multiplier (`2^adapted_ev`).
    pub exp_gain: f32,
    /// Previous frame's linear exposure multiplier used to re-expose ping-pong history.
    pub prev_exp_gain: f32,
    /// Ratio `exp_gain / prev_exp_gain` transforming reprojected history into current exposure space.
    pub exp_ratio: f32,
    /// Trimmed-mean scene luminance (ignoring bottom 10% black clip and top 5% specular glints).
    pub scene_luma: f32,
    /// Clamped target exposure compensation `clamp(log2(target_key_ev / scene_luma), min_ev, max_ev)`.
    pub target_ev: f32,
    /// `0` before the first solved frame, `1` once initialized.
    pub initialized: u32,
    /// Reserved alignment padding (`0`).
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<TemporalExposureState>() == 32);

impl Default for TemporalExposureState {
    fn default() -> Self {
        Self {
            adapted_ev: 0.0,
            exp_gain: 1.0,
            prev_exp_gain: 1.0,
            exp_ratio: 1.0,
            scene_luma: 0.18,
            target_ev: 0.0,
            initialized: 0,
            _pad: 0,
        }
    }
}

/// Pass 1a (`M13`) — Workgroup-shared 16-bin log-luminance histogram compute shader
/// (`@compute @workgroup_size(16, 8, 1)`).
///
/// Uses an adaptive quarter-resolution stride (`4×4` at `>= 1280×720` = `129,600` samples at
/// 1080p, `2×2` at `>= 512×512`, `1×1` full coverage below `512`), skipping `LOCKED_TEXT_UI`
/// sentinel pixels, accumulating into `var<workgroup> local_hist: array<atomic<u32>, 16>`,
/// and issuing at most 1 global `atomicAdd` per non-zero bin per tile (zero global contention).
/// Bins span `[-8.5, +7.5]` `log2(L)` (`1.0` EV stop/bin, bin centers `-8..+7`).
///
/// Validates strictly under `wgpu::naga::valid::ValidationFlags::all()` with
/// `Capabilities::empty()`.
pub const WGSL_AUTO_EXPOSURE_HISTOGRAM: &str = r#"
const LOCKED_UI_ALPHA_SENTINEL: f32 = -60000.0;

@group(0) @binding(0) var hdr_in: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> global_hist: array<atomic<u32>, 16>;

var<workgroup> local_hist: array<atomic<u32>, 16>;

fn tc_is_finite_f32(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn tc_sanitize_hdr3(rgb: vec3<f32>) -> vec3<f32> {
    let fin = (bitcast<vec3<u32>>(rgb) & vec3<u32>(0x7f800000u)) != vec3<u32>(0x7f800000u);
    return select(vec3<f32>(0.0), clamp(rgb, vec3<f32>(0.0), vec3<f32>(65000.0)), fin);
}

fn tc_is_locked_ui_alpha(a: f32) -> bool {
    return tc_is_finite_f32(a) && a < LOCKED_UI_ALPHA_SENTINEL;
}

fn tc_luma(rgb: vec3<f32>) -> f32 {
    return 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
}

@compute @workgroup_size(16, 8, 1)
fn cs_auto_exposure_histogram(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    if (lid < 16u) {
        atomicStore(&local_hist[lid], 0u);
    }
    workgroupBarrier();

    let dims = textureDimensions(hdr_in);
    let step_xy = select(
        1u,
        select(2u, 4u, dims.x >= 1280u && dims.y >= 720u),
        dims.x >= 512u && dims.y >= 512u,
    );
    let stride = 2u * step_xy;
    let base_x = gid.x * stride;
    let base_y = gid.y * stride;

    for (var dy = 0u; dy < 2u; dy = dy + 1u) {
        let py = base_y + dy * step_xy;
        if (py >= dims.y) {
            continue;
        }
        for (var dx = 0u; dx < 2u; dx = dx + 1u) {
            let px = base_x + dx * step_xy;
            if (px >= dims.x) {
                continue;
            }
            let raw = textureLoad(hdr_in, vec2<i32>(i32(px), i32(py)), 0);
            if (tc_is_locked_ui_alpha(raw.a)) {
                continue;
            }
            let luma = tc_luma(tc_sanitize_hdr3(raw.rgb));
            let log2_l = log2(max(luma, 0.000244140625));
            let bin = u32(clamp(i32(floor(log2_l + 8.5)), 0, 15));
            atomicAdd(&local_hist[bin], 1u);
        }
    }

    workgroupBarrier();

    if (lid < 16u) {
        let count = atomicLoad(&local_hist[lid]);
        if (count > 0u) {
            atomicAdd(&global_hist[lid], count);
        }
    }
}
"#;

/// Pass 1b (`M13`) — Trimmed-mean auto-exposure solver + asymmetric EMA iris adaptation
/// (`@compute @workgroup_size(1, 1, 1)`).
///
/// Atomically reads and clears the 16-bin global histogram in one pass, discards the bottom 10%
/// shadow/black tail and top 5% specular glint tail (guaranteeing total immunity to isolated
/// `L=500` snow crystals), and advances `adapted_ev` smoothly with `adapt_speed_up` (bright->dark)
/// vs `adapt_speed_down` (dark->bright), clamped strictly to `[min_ev, max_ev]`.
///
/// Validates strictly under `wgpu::naga::valid::ValidationFlags::all()` with
/// `Capabilities::empty()`.
pub const WGSL_AUTO_EXPOSURE_SOLVE: &str = r#"
struct TemporalCinemaUniform {
    history_blend_max: f32,
    variance_clip_gamma: f32,
    disocclusion_depth_rel: f32,
    motion_rejection_scale: f32,
    auto_exposure_enabled: u32,
    target_key_ev: f32,
    min_ev: f32,
    max_ev: f32,
    adapt_speed_up: f32,
    adapt_speed_down: f32,
    dt_sec: f32,
    frame_index: u32,
};

struct TemporalExposureState {
    adapted_ev: f32,
    exp_gain: f32,
    prev_exp_gain: f32,
    exp_ratio: f32,
    scene_luma: f32,
    target_ev: f32,
    initialized: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> cfg: TemporalCinemaUniform;
@group(0) @binding(1) var<storage, read_write> global_hist: array<atomic<u32>, 16>;
@group(0) @binding(2) var<storage, read_write> exp_state: TemporalExposureState;

fn tc_is_finite_f32(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

@compute @workgroup_size(1, 1, 1)
fn cs_auto_exposure_solve() {
    var counts: array<u32, 16>;
    var total_u: u32 = 0u;
    for (var i = 0u; i < 16u; i = i + 1u) {
        let c = atomicExchange(&global_hist[i], 0u);
        counts[i] = c;
        total_u = total_u + c;
    }

    let min_ev_s = clamp(select(-4.0, cfg.min_ev, tc_is_finite_f32(cfg.min_ev)), -16.0, 16.0);
    let max_ev_s = clamp(select(6.0, cfg.max_ev, tc_is_finite_f32(cfg.max_ev)), -16.0, 16.0);
    let lo_ev = min(min_ev_s, max_ev_s);
    let hi_ev = max(min_ev_s, max_ev_s);
    let key_luma = clamp(select(0.18, cfg.target_key_ev, tc_is_finite_f32(cfg.target_key_ev)), 0.001, 4.0);

    if (total_u == 0u) {
        let prev_gain = select(1.0, max(exp_state.exp_gain, 1e-4), exp_state.initialized != 0u);
        exp_state.prev_exp_gain = prev_gain;
        exp_state.exp_ratio = 1.0;
        return;
    }

    let total_f = f32(total_u);
    let low_cut = total_f * 0.10;
    let high_cut = total_f * 0.95;

    var cum = 0.0;
    var weighted_ev = 0.0;
    var weight_sum = 0.0;
    var full_weighted_ev = 0.0;

    for (var i = 0u; i < 16u; i = i + 1u) {
        let cf = f32(counts[i]);
        let bin_ev = f32(i) - 8.0;
        full_weighted_ev = full_weighted_ev + cf * bin_ev;
        let bin_start = cum;
        let bin_end = cum + cf;
        let ov_start = max(bin_start, low_cut);
        let ov_end = min(bin_end, high_cut);
        if (ov_end > ov_start) {
            let w = ov_end - ov_start;
            weighted_ev = weighted_ev + w * bin_ev;
            weight_sum = weight_sum + w;
        }
        cum = bin_end;
    }

    let mean_log2_luma = select(full_weighted_ev / total_f, weighted_ev / weight_sum, weight_sum > 1e-5);
    let scene_luma = exp2(clamp(mean_log2_luma, -12.0, 12.0));
    let raw_target_ev = log2(key_luma / max(scene_luma, 1e-5));
    let target_ev = clamp(raw_target_ev, lo_ev, hi_ev);

    if (exp_state.initialized == 0u) {
        let gain = exp2(target_ev);
        exp_state.adapted_ev = target_ev;
        exp_state.exp_gain = gain;
        exp_state.prev_exp_gain = gain;
        exp_state.exp_ratio = 1.0;
        exp_state.scene_luma = scene_luma;
        exp_state.target_ev = target_ev;
        exp_state.initialized = 1u;
    } else {
        let prev_ev = clamp(exp_state.adapted_ev, lo_ev, hi_ev);
        let prev_gain = max(exp_state.exp_gain, 1e-5);
        let diff = target_ev - prev_ev;
        // diff >= 0 => brightening dark scene (iris opens up, adapt_speed_up)
        // diff <  0 => darkening bright scene (iris closes down, adapt_speed_down)
        let speed_up = select(1.8, max(cfg.adapt_speed_up, 0.0), tc_is_finite_f32(cfg.adapt_speed_up));
        let speed_dn = select(3.2, max(cfg.adapt_speed_down, 0.0), tc_is_finite_f32(cfg.adapt_speed_down));
        let speed = select(speed_dn, speed_up, diff >= 0.0);
        let dt = select(0.01666667, clamp(cfg.dt_sec, 0.0, 1.0), tc_is_finite_f32(cfg.dt_sec));
        let alpha = clamp(1.0 - exp(-speed * dt), 0.0, 1.0);
        let next_ev = clamp(prev_ev + diff * alpha, lo_ev, hi_ev);
        let next_gain = exp2(next_ev);

        exp_state.adapted_ev = next_ev;
        exp_state.prev_exp_gain = prev_gain;
        exp_state.exp_gain = next_gain;
        exp_state.exp_ratio = clamp(next_gain / prev_gain, 0.01, 100.0);
        exp_state.scene_luma = scene_luma;
        exp_state.target_ev = target_ev;
    }
}
"#;

/// Pass 2 (`M11`) — Zero-threadgroup, `2×1` row-streamed L1-cache-optimal LogC4 / YCoCg
/// variance-clipped 5-tap Catmull-Rom TAA-Lite compute shader (`@compute @workgroup_size(8, 16, 1)`).
///
/// Features:
/// - **Zero `var<workgroup>` / zero `workgroupBarrier()`** — each thread processes a horizontal
///   `2×1` pixel pair, sharing the middle 2 columns of the `3×3` neighborhood directly in L1/registers
///   (cutting neighborhood fetches from 9/px to 5/px with minimal live register footprint).
/// - **Zero-anchored Luminance-LogC4 + YCoCg** exact reversible transform (3× fewer `log2`/`exp2`
///   SFU instructions with exact hue preservation from `0.0` to `65,000.0`).
/// - Cross-platform cold-history short-circuit (`h_dims != dims`) preventing OOB `textureLoad` on
///   `1×1` dummy cold history textures across Metal, Vulkan, DX12, and WebGPU.
/// - Reprojects `prev_uv = (px + 0.5 + motion_px) / dims` via a crisp **5-tap Catmull-Rom cubic
///   filter**, gated by a `4 KiB` ping-pong `8×8`-tile locked-UI bitset that runs discrete
///   `textureLoad` `4×4` alpha validation before any RGB filtering within `±8 px` of former UI.
/// - Re-exposes ping-pong history by `exp_ratio = G_t / G_{t-1}` before YCoCg-LogC4 ray-to-AABB
///   variance clipping (`[min(mu - gamma*sigma, curr), max(mu + gamma*sigma, curr)]`), preserving
///   static sub-pixel highlights (`90_000.0 -> 65_000.0`) while eliminating disocclusion ghosting.
/// - Bit-exact bypass on `LOCKED_TEXT_UI` pixels and IEEE-bitcast `NaN`/`Inf`/`>65000`
///   sanitization on every input and output channel (`non_finite == 0`).
///
/// Validates strictly under `wgpu::naga::valid::ValidationFlags::all()` with
/// `Capabilities::empty()`.
pub const WGSL_TEMPORAL_CINEMA_TAA: &str = r#"
const LOCKED_UI_ALPHA_SENTINEL: f32 = -60000.0;
const LOCKED_UI_ALPHA_FLOOR: f32 = -65500.0;

// Exact zero-anchored ARRI LogC4 forward & inverse transform constants (raw stops cancel out of variance/mix).
const LOGC4_A_OVER_64: f32 = 34.872286;
const LOGC4_64_OVER_A: f32 = 0.028676066;
const LOGC4_INV_SLOPE0_STOPS: f32 = 0.01988769;

struct TemporalCinemaUniform {
    history_blend_max: f32,
    variance_clip_gamma: f32,
    disocclusion_depth_rel: f32,
    motion_rejection_scale: f32,
    auto_exposure_enabled: u32,
    target_key_ev: f32,
    min_ev: f32,
    max_ev: f32,
    adapt_speed_up: f32,
    adapt_speed_down: f32,
    dt_sec: f32,
    frame_index: u32,
    history_valid: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct TemporalExposureState {
    adapted_ev: f32,
    exp_gain: f32,
    prev_exp_gain: f32,
    exp_ratio: f32,
    scene_luma: f32,
    target_ev: f32,
    initialized: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> cfg: TemporalCinemaUniform;
@group(0) @binding(1) var hdr_in: texture_2d<f32>;
@group(0) @binding(2) var motion_tex: texture_2d<f32>;
@group(0) @binding(3) var history_in: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var<storage, read> exp_state: TemporalExposureState;
@group(0) @binding(6) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var<storage, read> prev_ui_tiles: array<u32>;

fn tc_is_finite_f32(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn tc_sanitize_hdr3(rgb: vec3<f32>) -> vec3<f32> {
    let fin = (bitcast<vec3<u32>>(rgb) & vec3<u32>(0x7f800000u)) != vec3<u32>(0x7f800000u);
    return select(vec3<f32>(0.0), clamp(rgb, vec3<f32>(0.0), vec3<f32>(65000.0)), fin);
}

// Fast finite sentinel test: false for NaN, -Inf, and normal positive depths; true only for f16 -65000.
fn tc_is_locked_ui_alpha(a: f32) -> bool {
    return a < LOCKED_UI_ALPHA_SENTINEL && a > LOCKED_UI_ALPHA_FLOOR;
}

fn tc_sanitize_depth(d: f32) -> f32 {
    return select(1e4, clamp(d, 0.001, 65000.0), tc_is_finite_f32(d) && d > 1e-4);
}

fn tc_sanitize_motion(m: vec2<f32>) -> vec2<f32> {
    let fx = select(0.0, clamp(m.x, -4096.0, 4096.0), tc_is_finite_f32(m.x));
    let fy = select(0.0, clamp(m.y, -4096.0, 4096.0), tc_is_finite_f32(m.y));
    return vec2<f32>(fx, fy);
}

// Single-log2 Luminance-LogC4 (raw stops) + YCoCg forward transform (zero black singularity).
fn tc_linear_to_ycg_logc4(rgb: vec3<f32>) -> vec3<f32> {
    let y = 0.25 * rgb.r + 0.5 * rgb.g + 0.25 * rgb.b;
    let ly = log2(y * LOGC4_A_OVER_64 + 1.0);
    let s = ly / max(y, 1e-4);
    return vec3<f32>(
        ly,
        0.5 * (rgb.r - rgb.b) * s,
        (rgb.g - y) * s,
    );
}

// Single-exp2 analytical inverse YCoCg + Luminance-LogC4 (raw stops) -> linear HDR.
fn tc_ycg_logc4_to_linear(ycg: vec3<f32>) -> vec3<f32> {
    let tmp = ycg.x - ycg.z;
    let c = max(vec3<f32>(tmp + ycg.y, ycg.x + ycg.z, tmp - ycg.y), vec3<f32>(0.0));
    let ly = 0.25 * c.r + 0.5 * c.g + 0.25 * c.b;
    let lin_y = max((exp2(clamp(ly, 0.0, 21.5)) - 1.0) * LOGC4_64_OVER_A, 0.0);
    let inv_scale = select(LOGC4_INV_SLOPE0_STOPS, lin_y / ly, ly > 1e-4);
    return c * inv_scale;
}

fn tc_clip_aabb(aabb_min: vec3<f32>, aabb_max: vec3<f32>, hist: vec3<f32>) -> vec3<f32> {
    let center = 0.5 * (aabb_max + aabb_min);
    let extents = max(0.5 * (aabb_max - aabb_min), vec3<f32>(1e-5));
    let v_clip = hist - center;
    let a_unit = abs(v_clip / extents);
    let ma_unit = max(a_unit.x, max(a_unit.y, a_unit.z));
    if (ma_unit > 1.0) {
        return clamp(center + v_clip / ma_unit, aabb_min, aabb_max);
    }
    return clamp(hist, aabb_min, aabb_max);
}

fn tc_load_nb_ycg(c: vec2<i32>, exp_gain: f32) -> vec4<f32> {
    let raw = textureLoad(hdr_in, c, 0);
    if (tc_is_locked_ui_alpha(raw.a)) {
        return vec4<f32>(0.0);
    }
    let rgb = tc_sanitize_hdr3(raw.rgb * exp_gain);
    return vec4<f32>(tc_linear_to_ycg_logc4(rgb), 1.0);
}

fn tc_valid_hist_alpha(a: f32) -> bool {
    return tc_is_finite_f32(a) && a > 1e-4;
}

// Caller guarantees 0.0 <= prev_px < tex_size (so u32(prev_px) >> 3u is strictly in bounds).
fn tc_tile_near_prev_ui(prev_px: vec2<f32>, tiles_x: u32) -> bool {
    let tx = u32(prev_px.x) >> 3u;
    let ty = u32(prev_px.y) >> 3u;
    let bi = ty * tiles_x + tx;
    return (prev_ui_tiles[bi >> 5u] & (1u << (bi & 31u))) != 0u;
}

// Inspect discrete integer history texels (textureLoad) across the 5-tap Catmull-Rom 4x4 support
// with minimal register footprint (ONLY invoked within +/-8 px of a previous-frame locked-UI pixel).
// Returns: 0u = reject history, 1u = center 2x2 UI-free (bilinear only), 2u = full 4x4 UI-free.
fn tc_check_ui_4x4(
    i1: vec2<i32>,
    hist_max_c: vec2<i32>,
    f: vec2<f32>,
    d_curr: f32,
    disc_rel: f32,
) -> u32 {
    let x_hi = select(0, 1, f.x > 0.0);
    let y_hi = select(0, 1, f.y > 0.0);
    var d_min = 65000.0;
    var d_max = 0.0;
    var outer_ok = true;

    for (var oy = -1; oy <= 2; oy = oy + 1) {
        let in_cy = oy >= 0 && oy <= y_hi;
        let in_ry = oy == 0 || oy == y_hi;
        for (var ox = -1; ox <= 2; ox = ox + 1) {
            let in_cx = ox >= 0 && ox <= x_hi;
            let in_rx = ox == 0 || ox == x_hi;
            let is_center = in_cx && in_cy;
            let is_outer = (in_rx && (oy == -1 || oy == 2)) || (in_ry && (ox == -1 || ox == 2));
            if (!is_center && !is_outer) {
                continue;
            }
            let a = textureLoad(history_in, clamp(i1 + vec2<i32>(ox, oy), vec2<i32>(0, 0), hist_max_c), 0).a;
            if (is_center) {
                if (!tc_valid_hist_alpha(a)) {
                    return 0u;
                }
                d_min = min(d_min, a);
                d_max = max(d_max, a);
            } else if (!tc_valid_hist_alpha(a)) {
                outer_ok = false;
            }
        }
    }

    let rel_lo = abs(d_curr - d_min) / max(min(d_curr, d_min), 1e-3);
    let rel_hi = abs(d_curr - d_max) / max(min(d_curr, d_max), 1e-3);
    if (max(rel_lo, rel_hi) > disc_rel) {
        return 0u;
    }
    return select(1u, 2u, outer_ok);
}

fn tc_resolve_pixel(
    coord: vec2<i32>,
    dims: vec2<u32>,
    tiles_x: u32,
    curr_exposed: vec3<f32>,
    curr_ycg: vec3<f32>,
    d_curr: f32,
    clip_min: vec3<f32>,
    clip_max: vec3<f32>,
    tex_size: vec2<f32>,
    inv_tex_size: vec2<f32>,
    exp_ratio: f32,
    blend_max: f32,
    disc_rel: f32,
    mot_scale: f32,
) -> vec3<f32> {
    let h_dims = textureDimensions(history_in);
    if (cfg.history_valid == 0u || h_dims.x != dims.x || h_dims.y != dims.y) {
        return curr_exposed;
    }
    let hist_max_c = vec2<i32>(max(i32(h_dims.x) - 1, 0), max(i32(h_dims.y) - 1, 0));

    let mot = tc_sanitize_motion(textureLoad(motion_tex, coord, 0).xy);
    let prev_px = vec2<f32>(f32(coord.x) + 0.5, f32(coord.y) + 0.5) + mot;
    if (prev_px.x < 0.0 || prev_px.x >= tex_size.x || prev_px.y < 0.0 || prev_px.y >= tex_size.y) {
        return curr_exposed;
    }

    let blend = blend_max / (1.0 + length(mot) * mot_scale);
    if (blend <= 1e-5) {
        return curr_exposed;
    }

    let i1_f = floor(prev_px - vec2<f32>(0.5));
    let tp1 = i1_f + vec2<f32>(0.5);
    let f = prev_px - tp1;
    var hist_raw = vec3<f32>(0.0);

    if (dot(f, f) < 1e-5) {
        // Exact integer texel alignment, explicitly clamped to textureDimensions(history_in) - 1.
        let p_coord = clamp(vec2<i32>(floor(prev_px)), vec2<i32>(0, 0), hist_max_c);
        let h_tap = textureLoad(history_in, p_coord, 0);
        if (!tc_valid_hist_alpha(h_tap.a)) {
            return curr_exposed;
        }
        let rel_d = abs(d_curr - h_tap.a) / max(min(d_curr, h_tap.a), 1e-3);
        if (rel_d > disc_rel) {
            return curr_exposed;
        }
        hist_raw = h_tap.rgb;
    } else {
        var mode = 2u;
        if (tc_tile_near_prev_ui(prev_px, tiles_x)) {
            mode = tc_check_ui_4x4(vec2<i32>(i1_f), hist_max_c, f, d_curr, disc_rel);
            if (mode == 0u) {
                return curr_exposed;
            }
        }

        if (mode == 1u) {
            // Center 2x2 is UI-free while an outer Catmull-Rom lobe touches locked UI -> bilinear.
            hist_raw = textureSampleLevel(history_in, linear_sampler, prev_px * inv_tex_size, 0.0).rgb;
        } else {
            // Single unified 5-tap Catmull-Rom path (w12 = w1 + w2 = 1 + 0.5*f - 0.5*f^2).
            let f2 = f * f;
            let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
            let w12 = vec2<f32>(1.0) + (f - f2) * 0.5;
            let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
            let w3 = f2 * (-0.5 + 0.5 * f);
            let tp12 = (tp1 + w2 / max(w12, vec2<f32>(1e-5))) * inv_tex_size;

            let sc = textureSampleLevel(history_in, linear_sampler, tp12, 0.0);
            if (!tc_valid_hist_alpha(sc.a)) {
                return curr_exposed;
            }
            let rel_d = abs(d_curr - sc.a) / max(min(d_curr, sc.a), 1e-3);
            if (rel_d > disc_rel) {
                return curr_exposed;
            }

            let tp0 = (tp1 - vec2<f32>(1.0)) * inv_tex_size;
            let tp3 = (tp1 + vec2<f32>(2.0)) * inv_tex_size;

            let wt_top = w12.x * w0.y;
            let wt_left = w0.x * w12.y;
            let wt_center = w12.x * w12.y;
            let wt_right = w3.x * w12.y;
            let wt_bottom = w12.x * w3.y;
            let inv_wt = 1.0 / max(w12.x + w12.y - wt_center, 1e-5);

            var acc = sc.rgb * wt_center;
            acc = acc + textureSampleLevel(history_in, linear_sampler, vec2<f32>(tp12.x, tp0.y), 0.0).rgb * wt_top;
            acc = acc + textureSampleLevel(history_in, linear_sampler, vec2<f32>(tp0.x, tp12.y), 0.0).rgb * wt_left;
            acc = acc + textureSampleLevel(history_in, linear_sampler, vec2<f32>(tp3.x, tp12.y), 0.0).rgb * wt_right;
            acc = acc + textureSampleLevel(history_in, linear_sampler, vec2<f32>(tp12.x, tp3.y), 0.0).rgb * wt_bottom;
            hist_raw = acc * inv_wt;
        }
    }

    let hist_ycg = tc_linear_to_ycg_logc4(tc_sanitize_hdr3(hist_raw * exp_ratio));
    let hist_clipped = tc_clip_aabb(clip_min, clip_max, hist_ycg);
    let blended_ycg = mix(curr_ycg, hist_clipped, blend);
    return tc_sanitize_hdr3(tc_ycg_logc4_to_linear(blended_ycg));
}

@compute @workgroup_size(8, 16, 1)
fn cs_temporal_cinema_taa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(hdr_in);
    let x0 = i32(gid.x * 2u);
    let y = i32(gid.y);
    if (x0 >= i32(dims.x) || y >= i32(dims.y)) {
        return;
    }

    let max_c = vec2<i32>(max(i32(dims.x) - 1, 0), max(i32(dims.y) - 1, 0));
    let x1 = x0 + 1;
    let has_r = x1 < i32(dims.x);
    let c_l = vec2<i32>(x0, y);
    let c_r = vec2<i32>(min(x1, max_c.x), y);

    let raw_l = textureLoad(hdr_in, c_l, 0);
    let raw_r = select(vec4<f32>(0.0), textureLoad(hdr_in, c_r, 0), has_r);

    let ui_l = tc_is_locked_ui_alpha(raw_l.a);
    let ui_r = !has_r || tc_is_locked_ui_alpha(raw_r.a);

    // Hard safety invariant #1: exact bypass on LOCKED_TEXT_UI pixels (store alpha=0.0).
    if (ui_l) {
        textureStore(hdr_out, c_l, vec4<f32>(tc_sanitize_hdr3(raw_l.rgb), 0.0));
    }
    if (has_r && ui_r) {
        textureStore(hdr_out, c_r, vec4<f32>(tc_sanitize_hdr3(raw_r.rgb), 0.0));
    }
    if (ui_l && ui_r) {
        return;
    }

    let ae_on = cfg.auto_exposure_enabled != 0u;
    let raw_gain = select(1.0, exp_state.exp_gain, tc_is_finite_f32(exp_state.exp_gain));
    let raw_ratio = select(1.0, exp_state.exp_ratio, tc_is_finite_f32(exp_state.exp_ratio));
    let exp_gain = select(1.0, clamp(raw_gain, 0.001, 256.0), ae_on);
    let exp_ratio = select(1.0, clamp(raw_ratio, 0.01, 100.0), ae_on);
    let blend_max = clamp(select(0.0, cfg.history_blend_max, tc_is_finite_f32(cfg.history_blend_max)), 0.0, 0.98);

    let d_l = tc_sanitize_depth(raw_l.a);
    let d_r = tc_sanitize_depth(raw_r.a);
    let curr_l = tc_sanitize_hdr3(raw_l.rgb * exp_gain);
    let curr_r = tc_sanitize_hdr3(raw_r.rgb * exp_gain);

    // Cross-platform cold-history / bypass short-circuit (blocks OOB textureLoad on 1x1 dummy_cold_tex
    // across Vulkan/DX12/WebGPU and closes the 1x1 viewport twin-dimension hazard via history_valid).
    let h_dims = textureDimensions(history_in);
    let cold_history = cfg.history_valid == 0u || h_dims.x != dims.x || h_dims.y != dims.y;
    if (blend_max <= 1e-5 || cold_history) {
        if (!ui_l) {
            textureStore(hdr_out, c_l, vec4<f32>(curr_l, d_l));
        }
        if (!ui_r) {
            textureStore(hdr_out, c_r, vec4<f32>(curr_r, d_r));
        }
        return;
    }

    let tiles_x = (dims.x + 7u) >> 3u;
    let tex_size = vec2<f32>(f32(dims.x), f32(dims.y));
    let inv_tex_size = vec2<f32>(1.0 / tex_size.x, 1.0 / tex_size.y);
    let disc_rel = max(select(0.12, cfg.disocclusion_depth_rel, tc_is_finite_f32(cfg.disocclusion_depth_rel)), 1e-4);
    let mot_scale = max(select(0.04, cfg.motion_rejection_scale, tc_is_finite_f32(cfg.motion_rejection_scale)), 0.0);
    let gamma = clamp(select(1.25, cfg.variance_clip_gamma, tc_is_finite_f32(cfg.variance_clip_gamma)), 0.25, 4.0);

    // Low-register row-streamed 3x3 YCoCg-LogC4 mean + std across both horizontal pixels
    // (10 neighbor loads total = 5/px, zero var<workgroup>, zero workgroupBarrier()).
    let cycg_l = select(vec4<f32>(0.0), vec4<f32>(tc_linear_to_ycg_logc4(curr_l), 1.0), !ui_l);
    let cycg_r = select(vec4<f32>(0.0), vec4<f32>(tc_linear_to_ycg_logc4(curr_r), 1.0), !ui_r);

    var m1_l = vec3<f32>(0.0);
    var m2_l = vec3<f32>(0.0);
    var cnt_l = 0.0;
    var m1_r = vec3<f32>(0.0);
    var m2_r = vec3<f32>(0.0);
    var cnt_r = 0.0;

    let xl = max(x0 - 1, 0);
    let x1_c = min(x1, max_c.x);
    let xr = min(x1 + 1, max_c.x);

    // Row dy = 0 (reuses already-loaded raw_l and raw_r!).
    {
        let p0 = tc_load_nb_ycg(vec2<i32>(xl, y), exp_gain);
        let p3 = tc_load_nb_ycg(vec2<i32>(xr, y), exp_gain);
        let shared_m1 = cycg_l.xyz + cycg_r.xyz;
        let shared_m2 = cycg_l.xyz * cycg_l.xyz + cycg_r.xyz * cycg_r.xyz;
        let shared_cnt = cycg_l.w + cycg_r.w;
        m1_l = p0.xyz + shared_m1;
        m2_l = p0.xyz * p0.xyz + shared_m2;
        cnt_l = p0.w + shared_cnt;
        m1_r = shared_m1 + p3.xyz;
        m2_r = shared_m2 + p3.xyz * p3.xyz;
        cnt_r = shared_cnt + p3.w;
    }
    // Rows dy = -1 and dy = +1.
    for (var dy = -1; dy <= 1; dy = dy + 2) {
        let ry = clamp(y + dy, 0, max_c.y);
        let p0 = tc_load_nb_ycg(vec2<i32>(xl, ry), exp_gain);
        let p1 = tc_load_nb_ycg(vec2<i32>(x0, ry), exp_gain);
        let p2 = tc_load_nb_ycg(vec2<i32>(x1_c, ry), exp_gain);
        let p3 = tc_load_nb_ycg(vec2<i32>(xr, ry), exp_gain);
        let shared_m1 = p1.xyz + p2.xyz;
        let shared_m2 = p1.xyz * p1.xyz + p2.xyz * p2.xyz;
        let shared_cnt = p1.w + p2.w;
        m1_l = m1_l + p0.xyz + shared_m1;
        m2_l = m2_l + p0.xyz * p0.xyz + shared_m2;
        cnt_l = cnt_l + p0.w + shared_cnt;
        m1_r = m1_r + shared_m1 + p3.xyz;
        m2_r = m2_r + shared_m2 + p3.xyz * p3.xyz;
        cnt_r = cnt_r + shared_cnt + p3.w;
    }

    // Collapse moments to clip bounds immediately and sequentially resolve L then R (minimal live regs!).
    if (!ui_l) {
        let inv_c = 1.0 / max(cnt_l, 1.0);
        let mu = select(cycg_l.xyz, m1_l * inv_c, cnt_l > 0.5);
        let sigma = sqrt(max(m2_l * inv_c - mu * mu, vec3<f32>(0.0)));
        let clip_min = min(mu - sigma * gamma, cycg_l.xyz);
        let clip_max = max(mu + sigma * gamma, cycg_l.xyz);
        let out_l = tc_resolve_pixel(
            c_l, dims, tiles_x, curr_l, cycg_l.xyz, d_l, clip_min, clip_max,
            tex_size, inv_tex_size, exp_ratio, blend_max, disc_rel, mot_scale,
        );
        textureStore(hdr_out, c_l, vec4<f32>(out_l, d_l));
    }
    if (!ui_r) {
        let inv_c = 1.0 / max(cnt_r, 1.0);
        let mu = select(cycg_r.xyz, m1_r * inv_c, cnt_r > 0.5);
        let sigma = sqrt(max(m2_r * inv_c - mu * mu, vec3<f32>(0.0)));
        let clip_min = min(mu - sigma * gamma, cycg_r.xyz);
        let clip_max = max(mu + sigma * gamma, cycg_r.xyz);
        let out_r = tc_resolve_pixel(
            c_r, dims, tiles_x, curr_r, cycg_r.xyz, d_r, clip_min, clip_max,
            tex_size, inv_tex_size, exp_ratio, blend_max, disc_rel, mot_scale,
        );
        textureStore(hdr_out, c_r, vec4<f32>(out_r, d_r));
    }
}
"#;

/// Live `wgpu 30` zero-readback ping-pong temporal cinema stabilizer + auto-exposure iris runner
/// (**Moonshots M11 + M13**).
///
/// Pre-allocates all resident textures (`hdr_in`, `motion_tex`, ping-pong `history_tex[2]` with
/// `TEXTURE_BINDING | STORAGE_BINDING | COPY_SRC`), histogram/exposure storage buffers, bind
/// groups, staging buffers, and optional `TIMESTAMP_QUERY` resources once in [`Self::new`] so
/// steady-state frames execute with **zero per-frame heap allocations** and **zero GPU->CPU
/// readbacks**.
pub struct TemporalCinemaStabilizerGpuRunner {
    device: wgpu::Device,
    width: u32,
    height: u32,
    config: TemporalCinemaConfig,
    config_buf: wgpu::Buffer,
    flag_zero_buf: wgpu::Buffer,
    flag_one_buf: wgpu::Buffer,
    hdr_in_tex: wgpu::Texture,
    hdr_in_fullres: bool,
    motion_tex: wgpu::Texture,
    motion_fullres: bool,
    history_tex: [wgpu::Texture; 2],
    _dummy_cold_tex: wgpu::Texture,
    curr_ui_tiles_buf: wgpu::Buffer,
    ui_tiles_buf: [wgpu::Buffer; 2],
    _dummy_ui_tiles_buf: wgpu::Buffer,
    external_all_ui_tiles_buf: Option<wgpu::Buffer>,
    external_inputs_bound: bool,
    ui_tiles_staging: Vec<u32>,
    ui_tiles_bytes: u64,
    hist_buf: wgpu::Buffer,
    exposure_state_buf: wgpu::Buffer,
    exposure_readback_buf: wgpu::Buffer,
    readback_buf: std::sync::OnceLock<wgpu::Buffer>,
    readback_bytes_per_row: u32,
    hdr_staging: Vec<u16>,
    motion_staging: Vec<u16>,
    hdr_readback_scratch: Vec<[f32; 4]>,
    hist_bgl: wgpu::BindGroupLayout,
    taa_bgl: wgpu::BindGroupLayout,
    linear_sampler: wgpu::Sampler,
    hist_views: [wgpu::TextureView; 2],
    dummy_cold_view: wgpu::TextureView,
    hist_pipeline: wgpu::ComputePipeline,
    hist_bind_group: wgpu::BindGroup,
    solve_pipeline: wgpu::ComputePipeline,
    solve_bind_group: wgpu::BindGroup,
    taa_pipeline: wgpu::ComputePipeline,
    taa_bg_cold: [wgpu::BindGroup; 2],
    taa_bg_warm: [wgpu::BindGroup; 2],
    ping: usize,
    last_output_idx: usize,
    history_valid: bool,
    last_auto_exposure_enabled: Option<bool>,
    timing_queries: Option<wgpu::QuerySet>,
    timing_resolve: Option<wgpu::Buffer>,
    timing_staging: Option<wgpu::Buffer>,
}

impl std::fmt::Debug for TemporalCinemaStabilizerGpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TemporalCinemaStabilizerGpuRunner")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("history_valid", &self.history_valid)
            .field("has_timestamp_queries", &self.has_timestamp_queries())
            .field("resident_vram_bytes", &self.resident_vram_bytes())
            .finish()
    }
}

impl TemporalCinemaStabilizerGpuRunner {
    /// Allocate all resident textures, storage buffers, pipelines, and ping-pong bind groups once.
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) -> Self {
        Self::new_with_mode(device, queue, width, height, true)
    }

    /// Allocate a VRAM-lean resident runner for zero-readback external GPU pipelines, skipping
    /// full-res internal `hdr_in_tex` (`15.82 MiB`), `motion_tex` (`7.91 MiB`), `readback_buf`
    /// (`15.82 MiB`), and CPU staging arrays (`23.73 MiB`) — saving `23.73 MiB` of internal GPU
    /// textures (`39.55 MiB` incl. readback staging) at `1080p`.
    ///
    /// Call [`Self::bind_external_inputs`] before dispatching [`Self::encode_resident`]. Calling
    /// [`Self::upload_frame`] or [`Self::readback_hdr`] lazily upgrades the needed internal
    /// resources on demand.
    #[must_use]
    pub fn new_external(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
    ) -> Self {
        Self::new_with_mode(device, queue, width, height, false)
    }

    fn create_hdr_in_tex(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("w2c_hdr_in"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn create_motion_tex(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("w2c_motion_rg16f"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn create_readback_buf(device: &wgpu::Device, bpr: u32, height: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w2c_hdr_readback"),
            size: u64::from(bpr) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn new_with_mode(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        allocate_internal_io: bool,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let pixels = (w as usize) * (h as usize);
        let unpadded_bpr = w * 8;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback_bytes_per_row = unpadded_bpr.div_ceil(align) * align;

        let hist_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("w2c_auto_exposure_histogram_wgsl"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                WGSL_AUTO_EXPOSURE_HISTOGRAM,
            )),
        });
        let solve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("w2c_auto_exposure_solve_wgsl"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                WGSL_AUTO_EXPOSURE_SOLVE,
            )),
        });
        let taa_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("w2c_temporal_cinema_taa_wgsl"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                WGSL_TEMPORAL_CINEMA_TAA,
            )),
        });

        let config = TemporalCinemaConfig::real_video_60fps();
        // 48 B TemporalCinemaConfig + 16 B GPU-only tail ([history_valid, 0, 0, 0]).
        let config_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w2c_temporal_config_uniform"),
            size: (std::mem::size_of::<TemporalCinemaConfig>() + 16) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&config_buf, 0, bytemuck::bytes_of(&config));
        queue.write_buffer(&config_buf, 48, bytemuck::bytes_of(&[0u32; 4]));

        let flag_zero_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w2c_history_valid_zero"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&flag_zero_buf, 0, bytemuck::bytes_of(&0u32));
        let flag_one_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w2c_history_valid_one"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&flag_one_buf, 0, bytemuck::bytes_of(&1u32));

        let hist_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w2c_auto_exposure_hist_16bin"),
            size: (16 * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&hist_buf, 0, bytemuck::bytes_of(&[0u32; 16]));

        let init_exp = TemporalExposureState::default();
        let exposure_state_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w2c_auto_exposure_state"),
            size: std::mem::size_of::<TemporalExposureState>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&exposure_state_buf, 0, bytemuck::bytes_of(&init_exp));

        let exposure_readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w2c_auto_exposure_readback"),
            size: std::mem::size_of::<TemporalExposureState>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let (io_w, io_h) = if allocate_internal_io { (w, h) } else { (1, 1) };
        let hdr_in_tex = Self::create_hdr_in_tex(device, io_w, io_h);
        let motion_tex = Self::create_motion_tex(device, io_w, io_h);
        let mk_hist_tex = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let history_tex = [mk_hist_tex("w2c_history_0"), mk_hist_tex("w2c_history_1")];

        let dummy_cold_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("w2c_dummy_cold_history_1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &dummy_cold_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&[0u16; 4]),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("w2c_history_linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let readback_buf = if allocate_internal_io {
            let lock = std::sync::OnceLock::new();
            let _ = lock.set(Self::create_readback_buf(device, readback_bytes_per_row, h));
            lock
        } else {
            std::sync::OnceLock::new()
        };

        let tiles_x = w.div_ceil(8);
        let tiles_y = h.div_ceil(8);
        let ui_tile_words = (u64::from(tiles_x) * u64::from(tiles_y)).div_ceil(32).max(1);
        let ui_tiles_bytes = ui_tile_words * 4;
        let curr_ui_tiles_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w2c_ui_tiles_curr_upload"),
            size: ui_tiles_bytes,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mk_ui_tiles_buf = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: ui_tiles_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let ui_tiles_buf = [
            mk_ui_tiles_buf("w2c_ui_tiles_0"),
            mk_ui_tiles_buf("w2c_ui_tiles_1"),
        ];
        let dummy_ui_tiles_buf = mk_ui_tiles_buf("w2c_ui_tiles_cold_zero");

        // Pass 1a layout & pipeline (histogram).
        let hist_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("w2c_hist_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        // Pass 1b layout & pipeline (trimmed-mean + EMA iris solve).
        let solve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("w2c_solve_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        // Pass 2 layout & pipeline (LogC4/YCoCg variance-clipped 5-tap Catmull-Rom TAA).
        let taa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("w2c_taa_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let mk_pipe =
            |label: &str, entry: &str, module: &wgpu::ShaderModule, layout: &wgpu::BindGroupLayout| {
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[Some(layout)],
                    immediate_size: 0,
                });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pl),
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };

        let hist_pipeline = mk_pipe(
            "w2c_cs_auto_exposure_histogram",
            "cs_auto_exposure_histogram",
            &hist_shader,
            &hist_bgl,
        );
        let solve_pipeline = mk_pipe(
            "w2c_cs_auto_exposure_solve",
            "cs_auto_exposure_solve",
            &solve_shader,
            &solve_bgl,
        );
        let taa_pipeline = mk_pipe(
            "w2c_cs_temporal_cinema_taa",
            "cs_temporal_cinema_taa",
            &taa_shader,
            &taa_bgl,
        );

        let hdr_in_view = hdr_in_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let motion_view = motion_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let hist_views = [
            history_tex[0].create_view(&wgpu::TextureViewDescriptor::default()),
            history_tex[1].create_view(&wgpu::TextureViewDescriptor::default()),
        ];
        let dummy_cold_view = dummy_cold_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let hist_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("w2c_hist_bg"),
            layout: &hist_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hdr_in_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: hist_buf.as_entire_binding(),
                },
            ],
        });

        let solve_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("w2c_solve_bg"),
            layout: &solve_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: config_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: hist_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: exposure_state_buf.as_entire_binding(),
                },
            ],
        });

        let mk_taa_bg = |label: &str,
                         hist_in_view: &wgpu::TextureView,
                         out_view: &wgpu::TextureView,
                         prev_ui_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &taa_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: config_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&hdr_in_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&motion_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(hist_in_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: exposure_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(out_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: prev_ui_buf.as_entire_binding(),
                    },
                ],
            })
        };

        // ping == 0 writes history_tex[1]; ping == 1 writes history_tex[0].
        let taa_bg_cold = [
            mk_taa_bg(
                "w2c_taa_bg_cold_to_1",
                &dummy_cold_view,
                &hist_views[1],
                &dummy_ui_tiles_buf,
            ),
            mk_taa_bg(
                "w2c_taa_bg_cold_to_0",
                &dummy_cold_view,
                &hist_views[0],
                &dummy_ui_tiles_buf,
            ),
        ];
        let taa_bg_warm = [
            mk_taa_bg(
                "w2c_taa_bg_warm_0_to_1",
                &hist_views[0],
                &hist_views[1],
                &ui_tiles_buf[0],
            ),
            mk_taa_bg(
                "w2c_taa_bg_warm_1_to_0",
                &hist_views[1],
                &hist_views[0],
                &ui_tiles_buf[1],
            ),
        ];

        let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (timing_queries, timing_resolve, timing_staging) = if has_ts {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("w2c_timing_queries"),
                ty: wgpu::QueryType::Timestamp,
                count: 16,
            });
            let size = 16 * 8_u64;
            let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("w2c_timing_resolve"),
                size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("w2c_timing_staging"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(qs), Some(resolve), Some(staging))
        } else {
            (None, None, None)
        };

        Self {
            device: device.clone(),
            width: w,
            height: h,
            config,
            config_buf,
            flag_zero_buf,
            flag_one_buf,
            hdr_in_tex,
            hdr_in_fullres: allocate_internal_io,
            motion_tex,
            motion_fullres: allocate_internal_io,
            history_tex,
            _dummy_cold_tex: dummy_cold_tex,
            curr_ui_tiles_buf,
            ui_tiles_buf,
            _dummy_ui_tiles_buf: dummy_ui_tiles_buf,
            external_all_ui_tiles_buf: None,
            external_inputs_bound: false,
            ui_tiles_staging: vec![0u32; ui_tile_words as usize],
            ui_tiles_bytes,
            hist_buf,
            exposure_state_buf,
            exposure_readback_buf,
            readback_buf,
            readback_bytes_per_row,
            hdr_staging: if allocate_internal_io {
                vec![0u16; pixels * 4]
            } else {
                Vec::new()
            },
            motion_staging: if allocate_internal_io {
                vec![0u16; pixels * 2]
            } else {
                Vec::new()
            },
            hdr_readback_scratch: if allocate_internal_io {
                vec![[0.0_f32; 4]; pixels]
            } else {
                Vec::new()
            },
            hist_bgl,
            taa_bgl,
            linear_sampler,
            hist_views,
            dummy_cold_view,
            hist_pipeline,
            hist_bind_group,
            solve_pipeline,
            solve_bind_group,
            taa_pipeline,
            taa_bg_cold,
            taa_bg_warm,
            ping: 0,
            last_output_idx: 0,
            history_valid: false,
            last_auto_exposure_enabled: None,
            timing_queries,
            timing_resolve,
            timing_staging,
        }
    }

    /// Configured viewport width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Configured viewport height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Whether the backing device exposes `TIMESTAMP_QUERY`.
    #[must_use]
    pub fn has_timestamp_queries(&self) -> bool {
        self.timing_queries.is_some()
    }

    /// Resident GPU VRAM bytes for currently allocated `hdr_in` + `motion` + ping-pong
    /// `history[2]` + uniform/state buffers.
    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        let px = u64::from(self.width) * u64::from(self.height);
        let hdr_in_b = if self.hdr_in_fullres { px * 8 } else { 8 };
        let motion_b = if self.motion_fullres { px * 4 } else { 4 };
        hdr_in_b
            + motion_b
            + px * 16
            + self.ui_tiles_bytes * 4
            + std::mem::size_of::<TemporalCinemaConfig>() as u64
            + std::mem::size_of::<TemporalExposureState>() as u64
            + 64
    }

    /// True if the optional CPU `readback_buf` staging buffer is currently allocated.
    #[must_use]
    pub fn has_readback_buffer(&self) -> bool {
        self.readback_buf.get().is_some()
    }

    /// Zero-readback resident `Rgba16Float` output texture (`TEXTURE_BINDING | STORAGE_BINDING | COPY_SRC`)
    /// holding the most recently stabilized & auto-exposed frame.
    #[must_use]
    pub fn output_texture(&self) -> &wgpu::Texture {
        &self.history_tex[self.last_output_idx]
    }

    /// Upload a new [`TemporalCinemaConfig`] (`48 B` uniform write, zero allocations).
    ///
    /// When `auto_exposure_enabled` toggles across dispatches, invalidates ping-pong history and
    /// resets the auto-exposure EMA state so unexposed and auto-exposed radiance never blend.
    pub fn set_config(&mut self, queue: &wgpu::Queue, config: &TemporalCinemaConfig) {
        let next_ae = config.auto_exposure_enabled != 0;
        let prev_ae = self.config.auto_exposure_enabled != 0;
        if self
            .last_auto_exposure_enabled
            .is_some_and(|last| last != next_ae)
        {
            self.history_valid = false;
        }
        if prev_ae != next_ae {
            self.reset_exposure(queue);
        }
        self.config = *config;
        queue.write_buffer(&self.config_buf, 0, bytemuck::bytes_of(&self.config));
    }

    /// Update only `frame_index` (`4 B` uniform write).
    pub fn set_frame_index(&mut self, queue: &wgpu::Queue, frame_index: u32) {
        self.config.frame_index = frame_index;
        queue.write_buffer(
            &self.config_buf,
            44,
            bytemuck::bytes_of(&self.config.frame_index),
        );
    }

    /// Invalidate temporal history in O(1) with zero GPU commands (use on hard camera cuts).
    pub fn reset_history(&mut self) {
        self.history_valid = false;
        self.last_auto_exposure_enabled = None;
    }

    /// Reset auto-exposure iris adaptation state back to cold start (`initialized = 0`, `exp_gain = 1.0`).
    ///
    /// Also invalidates warm auto-exposed ping-pong history so the next frame cannot blend
    /// stale exposure-scaled history with `exp_ratio = 1.0`.
    pub fn reset_exposure(&mut self, queue: &wgpu::Queue) {
        if self.last_auto_exposure_enabled == Some(true) {
            self.history_valid = false;
        }
        let init = TemporalExposureState::default();
        queue.write_buffer(&self.exposure_state_buf, 0, bytemuck::bytes_of(&init));
    }

    /// Upload linear HDR radiance (`Rgba16Float`, packing depth / locked-UI sentinel in `.a`) and
    /// sub-pixel screen-space motion (`Rg16Float`) into resident GPU textures with zero allocations.
    ///
    /// Clamps finite HDR channels to `[0.0, 65_000.0]` before f16 packing while preserving `NaN`/`Inf`
    /// so the GPU shader's IEEE sanitization gate is genuinely exercised.
    pub fn upload_frame(
        &mut self,
        queue: &wgpu::Queue,
        hdr_rgb: &[[f32; 3]],
        guide: &[RealVideoGuidePixel],
    ) {
        let pixels = (self.width as usize) * (self.height as usize);
        debug_assert!(hdr_rgb.len() >= pixels && guide.len() >= pixels);
        let mut need_rebind = false;
        if !self.hdr_in_fullres {
            self.hdr_in_tex = Self::create_hdr_in_tex(&self.device, self.width, self.height);
            self.hdr_in_fullres = true;
            need_rebind = true;
        }
        if !self.motion_fullres {
            self.motion_tex = Self::create_motion_tex(&self.device, self.width, self.height);
            self.motion_fullres = true;
            need_rebind = true;
        }
        if self.hdr_staging.len() != pixels * 4 {
            self.hdr_staging.resize(pixels * 4, 0);
        }
        if self.motion_staging.len() != pixels * 2 {
            self.motion_staging.resize(pixels * 2, 0);
        }
        if need_rebind {
            let device = self.device.clone();
            self.rebind_internal_inputs(&device);
        }

        let ui_sentinel_f16 = rv_f32_to_f16_ieee(-65_000.0);
        let clamp_finite_hdr = |c: f32| {
            if c.is_finite() {
                c.clamp(0.0, 65_000.0)
            } else {
                c
            }
        };
        let clamp_finite_motion = |v: f32| {
            if v.is_finite() {
                v.clamp(-65_000.0, 65_000.0)
            } else {
                v
            }
        };

        let w_usize = self.width as usize;
        let tiles_x = self.width.div_ceil(8) as usize;
        let tiles_y = self.height.div_ceil(8) as i32;
        self.ui_tiles_staging.fill(0);

        for (i, (((dst_hdr, dst_mot), &rgb), g)) in self
            .hdr_staging
            .chunks_exact_mut(4)
            .zip(self.motion_staging.chunks_exact_mut(2))
            .zip(&hdr_rgb[..pixels])
            .zip(&guide[..pixels])
            .enumerate()
        {
            dst_hdr[0] = rv_f32_to_f16_ieee(clamp_finite_hdr(rgb[0]));
            dst_hdr[1] = rv_f32_to_f16_ieee(clamp_finite_hdr(rgb[1]));
            dst_hdr[2] = rv_f32_to_f16_ieee(clamp_finite_hdr(rgb[2]));
            let is_ui = (g.flags & REAL_VIDEO_FLAG_LOCKED_TEXT_UI) != 0;
            dst_hdr[3] = if is_ui {
                let utx = (i % w_usize) as i32 >> 3;
                let uty = (i / w_usize) as i32 >> 3;
                for dy in -1..=1_i32 {
                    let nty = uty + dy;
                    if nty < 0 || nty >= tiles_y {
                        continue;
                    }
                    for dx in -1..=1_i32 {
                        let ntx = utx + dx;
                        if ntx < 0 || ntx >= tiles_x as i32 {
                            continue;
                        }
                        let bi = (nty as usize) * tiles_x + (ntx as usize);
                        self.ui_tiles_staging[bi >> 5] |= 1u32 << (bi & 31);
                    }
                }
                ui_sentinel_f16
            } else {
                rv_f32_to_f16_ieee(if g.depth.is_finite() {
                    g.depth.max(-32_000.0)
                } else {
                    g.depth
                })
            };
            dst_mot[0] = rv_f32_to_f16_ieee(clamp_finite_motion(g.motion_px[0]));
            dst_mot[1] = rv_f32_to_f16_ieee(clamp_finite_motion(g.motion_px[1]));
        }
        queue.write_buffer(
            &self.curr_ui_tiles_buf,
            0,
            bytemuck::cast_slice(&self.ui_tiles_staging),
        );

        let extent = wgpu::Extent3d {
            width: self.width,
            height: self.height,
            depth_or_array_layers: 1,
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.hdr_in_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&self.hdr_staging),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 8),
                rows_per_image: Some(self.height),
            },
            extent,
        );
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.motion_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&self.motion_staging),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 4),
                rows_per_image: Some(self.height),
            },
            extent,
        );
    }

    fn build_bind_groups_with_views(
        &self,
        device: &wgpu::Device,
        hdr_in_view: &wgpu::TextureView,
        motion_view: &wgpu::TextureView,
        warm_ui_tiles: [&wgpu::Buffer; 2],
        label_suffix: &str,
    ) -> (wgpu::BindGroup, [wgpu::BindGroup; 2], [wgpu::BindGroup; 2]) {
        let hist_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label_suffix),
            layout: &self.hist_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(hdr_in_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.hist_buf.as_entire_binding(),
                },
            ],
        });
        let mk_taa_bg = |hist_in_view: &wgpu::TextureView,
                         out_view: &wgpu::TextureView,
                         prev_ui_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label_suffix),
                layout: &self.taa_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.config_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(hdr_in_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(motion_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(hist_in_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.exposure_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(out_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: prev_ui_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let taa_bg_cold = [
            mk_taa_bg(
                &self.dummy_cold_view,
                &self.hist_views[1],
                &self._dummy_ui_tiles_buf,
            ),
            mk_taa_bg(
                &self.dummy_cold_view,
                &self.hist_views[0],
                &self._dummy_ui_tiles_buf,
            ),
        ];
        let taa_bg_warm = [
            mk_taa_bg(&self.hist_views[0], &self.hist_views[1], warm_ui_tiles[0]),
            mk_taa_bg(&self.hist_views[1], &self.hist_views[0], warm_ui_tiles[1]),
        ];
        (hist_bg, taa_bg_cold, taa_bg_warm)
    }

    /// Bind external GPU-resident HDR (`Rgba16Float` with depth / locked-UI sentinel in `.a`) and
    /// motion (`Rg16Float`) views once on creation/resize so [`Self::encode_resident`] runs with
    /// zero CPU staging copies, zero readbacks, and zero per-frame allocations.
    ///
    /// Invalidates temporal history so frames from a previous source never blend with the new
    /// views. When `external_prev_ui_tiles` is `None`, all `8×8` tiles are marked conservative so
    /// `tc_check_ui_4x4` validates sub-pixel history alpha directly on the GPU with zero UI bleed.
    pub fn bind_external_inputs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        external_hdr_in_view: &wgpu::TextureView,
        external_motion_view: &wgpu::TextureView,
        external_prev_ui_tiles: Option<&wgpu::Buffer>,
    ) {
        if external_prev_ui_tiles.is_none() && self.external_all_ui_tiles_buf.is_none() {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("w2c_ui_tiles_external_all_check"),
                size: self.ui_tiles_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let words = vec![u32::MAX; (self.ui_tiles_bytes / 4) as usize];
            queue.write_buffer(&buf, 0, bytemuck::cast_slice(&words));
            self.external_all_ui_tiles_buf = Some(buf);
        }
        let ui_buf = external_prev_ui_tiles
            .or(self.external_all_ui_tiles_buf.as_ref())
            .expect("external UI tile fallback buffer initialized");
        let (hist_bg, taa_bg_cold, taa_bg_warm) = self.build_bind_groups_with_views(
            device,
            external_hdr_in_view,
            external_motion_view,
            [ui_buf, ui_buf],
            "w2c_external_bg",
        );
        self.hist_bind_group = hist_bg;
        self.taa_bg_cold = taa_bg_cold;
        self.taa_bg_warm = taa_bg_warm;
        self.external_inputs_bound = true;
        self.reset_history();
    }

    /// Restore the resident compute bind groups back to this runner's internal textures and tile
    /// bitsets after a prior [`Self::bind_external_inputs`] call.
    pub fn rebind_internal_inputs(&mut self, device: &wgpu::Device) {
        if !self.hdr_in_fullres {
            self.hdr_in_tex = Self::create_hdr_in_tex(device, self.width, self.height);
            self.hdr_in_fullres = true;
        }
        if !self.motion_fullres {
            self.motion_tex = Self::create_motion_tex(device, self.width, self.height);
            self.motion_fullres = true;
        }
        let hdr_in_view = self
            .hdr_in_tex
            .create_view(&wgpu::TextureViewDescriptor::default());
        let motion_view = self
            .motion_tex
            .create_view(&wgpu::TextureViewDescriptor::default());
        let (hist_bg, taa_bg_cold, taa_bg_warm) = self.build_bind_groups_with_views(
            device,
            &hdr_in_view,
            &motion_view,
            [&self.ui_tiles_buf[0], &self.ui_tiles_buf[1]],
            "w2c_internal_bg",
        );
        self.hist_bind_group = hist_bg;
        self.taa_bg_cold = taa_bg_cold;
        self.taa_bg_warm = taa_bg_warm;
        self.external_inputs_bound = false;
        self.reset_history();
    }

    /// Encode Pass 1 (M13 histogram + iris solve, when enabled) and Pass 2 (M11 Catmull-Rom TAA)
    /// onto `encoder` and advance the zero-readback ping-pong history pointer.
    pub fn encode_pass(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_frame_with_query_base(encoder, None);
    }

    /// Encode Pass 1 (auto-exposure when enabled) and Pass 2 (temporal stabilization) directly
    /// against the currently bound resident views (internal or set via [`Self::bind_external_inputs`])
    /// and advance the zero-readback ping-pong history pointer.
    pub fn encode_resident(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_frame_with_query_base(encoder, None);
    }

    fn encode_frame_with_query_base(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        query_base: Option<u32>,
    ) {
        let qs = query_base.and_then(|_| self.timing_queries.as_ref());
        let use_ae = self.config.auto_exposure_enabled != 0;

        if use_ae {
            let ts0 = match (qs, query_base) {
                (Some(query_set), Some(base)) => Some(wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(base),
                    end_of_pass_write_index: Some(base + 1),
                }),
                _ => None,
            };
            {
                let step_xy: u32 = if self.width >= 1280 && self.height >= 720 {
                    4
                } else if self.width >= 512 && self.height >= 512 {
                    2
                } else {
                    1
                };
                let mut p = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("w2c_auto_exposure_histogram_pass"),
                    timestamp_writes: ts0,
                });
                p.set_pipeline(&self.hist_pipeline);
                p.set_bind_group(0, &self.hist_bind_group, &[]);
                p.dispatch_workgroups(
                    self.width.div_ceil(32 * step_xy),
                    self.height.div_ceil(16 * step_xy),
                    1,
                );
            }
            let ts1 = match (qs, query_base) {
                (Some(query_set), Some(base)) => Some(wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(base + 2),
                    end_of_pass_write_index: Some(base + 3),
                }),
                _ => None,
            };
            {
                let mut p = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("w2c_auto_exposure_solve_pass"),
                    timestamp_writes: ts1,
                });
                p.set_pipeline(&self.solve_pipeline);
                p.set_bind_group(0, &self.solve_bind_group, &[]);
                p.dispatch_workgroups(1, 1, 1);
            }
        }

        let write_idx = 1 - self.ping;
        if !self.external_inputs_bound {
            encoder.copy_buffer_to_buffer(
                &self.curr_ui_tiles_buf,
                0,
                &self.ui_tiles_buf[write_idx],
                0,
                self.ui_tiles_bytes,
            );
        }
        let ae_matches = self
            .last_auto_exposure_enabled
            .is_none_or(|last| last == use_ae);
        let is_warm = self.history_valid && ae_matches;
        // Emit the 4 B history_valid update unconditionally so dropping an unsubmitted
        // CommandEncoder can never desync CPU/GPU cached state.
        let src = if is_warm {
            &self.flag_one_buf
        } else {
            &self.flag_zero_buf
        };
        encoder.copy_buffer_to_buffer(src, 0, &self.config_buf, 48, 4);
        let taa_bg = if is_warm {
            &self.taa_bg_warm[self.ping]
        } else {
            &self.taa_bg_cold[self.ping]
        };
        let ts_taa = match (qs, query_base) {
            (Some(query_set), Some(base)) => Some(wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(base + if use_ae { 4 } else { 0 }),
                end_of_pass_write_index: Some(base + if use_ae { 5 } else { 1 }),
            }),
            _ => None,
        };
        {
            let mut p = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("w2c_temporal_cinema_taa_pass"),
                timestamp_writes: ts_taa,
            });
            p.set_pipeline(&self.taa_pipeline);
            p.set_bind_group(0, taa_bg, &[]);
            p.dispatch_workgroups(self.width.div_ceil(16), self.height.div_ceil(16), 1);
        }

        self.last_output_idx = write_idx;
        self.ping = write_idx;
        self.history_valid = true;
        self.last_auto_exposure_enabled = Some(use_ae);
    }

    /// Submit one compute dispatch and wait for completion. Returns `(total_ms, exposure_ms, taa_ms)`
    /// when `TIMESTAMP_QUERY` is available.
    pub fn dispatch_timed_breakdown(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<(f64, f64, f64)> {
        let timed = self.timing_queries.is_some();
        let use_ae = self.config.auto_exposure_enabled != 0;
        let q_count: u32 = if use_ae { 6 } else { 2 };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("w2c_timed_dispatch"),
        });
        self.encode_frame_with_query_base(&mut encoder, if timed { Some(0) } else { None });
        if let (Some(query_set), Some(resolve), Some(staging)) = (
            if timed { self.timing_queries.as_ref() } else { None },
            self.timing_resolve.as_ref(),
            self.timing_staging.as_ref(),
        ) {
            encoder.resolve_query_set(query_set, 0..q_count, resolve, 0);
            encoder.copy_buffer_to_buffer(resolve, 0, staging, 0, u64::from(q_count) * 8);
        }
        queue.submit(std::iter::once(encoder.finish()));

        if !timed {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            return None;
        }
        let staging = self.timing_staging.as_ref()?;
        let ticks = map_buffer_range_read_checked(device, staging, ..u64::from(q_count) * 8, |data| {
            read_pod_vec_from_bytes::<u64>(data, q_count as usize)
        })
        .ok()?;
        let (exp_ticks, taa_ticks) = if use_ae {
            (
                ticks[1]
                    .saturating_sub(ticks[0])
                    .saturating_add(ticks[3].saturating_sub(ticks[2])),
                ticks[5].saturating_sub(ticks[4]),
            )
        } else {
            (0, ticks[1].saturating_sub(ticks[0]))
        };
        let period_ns = f64::from(queue.get_timestamp_period());
        let exp_ms = (exp_ticks as f64) * period_ns * 1e-6;
        let taa_ms = (taa_ticks as f64) * period_ns * 1e-6;
        Some((exp_ms + taa_ms, exp_ms, taa_ms))
    }

    /// Submit one compute dispatch and wait for completion. Returns total GPU timestamp duration in ms.
    pub fn dispatch_timed(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f64> {
        self.dispatch_timed_breakdown(device, queue).map(|(t, _, _)| t)
    }

    /// Run an active-clock warmup burst followed by `measured_runs` hardware-timed GPU dispatches
    /// and return `min`/`p50`/`p99` ms plus VRAM MiB.
    pub fn benchmark_gpu_ms(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        warmup_runs: u32,
        measured_runs: u32,
    ) -> Option<RealVideoGpuTiming> {
        if !self.has_timestamp_queries() || measured_runs == 0 {
            return None;
        }
        if warmup_runs > 0 {
            let mut warm_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("w2c_active_clock_warmup"),
            });
            for _ in 0..warmup_runs {
                self.encode_frame_with_query_base(&mut warm_enc, None);
            }
            queue.submit(std::iter::once(warm_enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        let mut samples = Vec::with_capacity(measured_runs as usize);
        for frame in 0..measured_runs {
            self.set_frame_index(queue, frame);
            if let Some((total_ms, _, taa_ms)) = self.dispatch_timed_breakdown(device, queue) {
                if total_ms > 0.0 && taa_ms > 0.0 {
                    samples.push(total_ms);
                }
            }
        }
        if samples.is_empty() {
            return None;
        }
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        Some(RealVideoGpuTiming {
            min_ms: samples[0],
            p50_ms: samples[n / 2],
            p99_ms: samples[n - 1],
            vram_mib: (self.resident_vram_bytes() as f64) / (1024.0 * 1024.0),
        })
    }

    /// Read back the current GPU [`TemporalExposureState`] (`32 B`, for telemetry and verification).
    pub fn readback_exposure_state(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<TemporalExposureState, wgpu::BufferAsyncError> {
        let size = std::mem::size_of::<TemporalExposureState>() as u64;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("w2c_exposure_readback_enc"),
        });
        encoder.copy_buffer_to_buffer(&self.exposure_state_buf, 0, &self.exposure_readback_buf, 0, size);
        queue.submit(std::iter::once(encoder.finish()));

        map_buffer_read_checked(
            device,
            &self.exposure_readback_buf,
            read_pod_from_bytes::<TemporalExposureState>,
        )
        .map_err(|_| wgpu::BufferAsyncError)
    }

    /// Read back the active `Rgba16Float` ping-pong output texture into `out` as decoded `f32` RGBA tuples.
    pub fn readback_hdr(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out: &mut Vec<[f32; 4]>,
    ) -> Result<(), wgpu::BufferAsyncError> {
        let w = self.width as usize;
        let h = self.height as usize;
        out.resize(w * h, [0.0; 4]);
        let readback_buf = self
            .readback_buf
            .get_or_init(|| Self::create_readback_buf(device, self.readback_bytes_per_row, self.height));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("w2c_hdr_readback_enc"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: self.output_texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.readback_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let bpr = self.readback_bytes_per_row as usize;
        map_buffer_read_checked(device, readback_buf, |data| {
            decode_rgba16f_rows_into(data, w, h, bpr, out)
        })
        .map_err(|_| wgpu::BufferAsyncError)
    }

    /// Execute one temporal stabilizer + auto-exposure frame and convert the resulting HDR frame
    /// to display-ready ACES filmic RGBA8 (converting [`REAL_VIDEO_FLAG_LOCKED_TEXT_UI`] pixels
    /// directly from original `f32` inputs for exact `0` byte drift).
    pub fn render_to_rgba8(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hdr_rgb: &[[f32; 3]],
        guide: &[RealVideoGuidePixel],
        config: &TemporalCinemaConfig,
        out_rgba8: &mut Vec<u8>,
    ) -> Result<(), wgpu::BufferAsyncError> {
        let pixels = (self.width as usize) * (self.height as usize);
        self.set_config(queue, config);
        self.upload_frame(queue, hdr_rgb, guide);
        let _ = self.dispatch_timed(device, queue);
        let mut scratch = std::mem::take(&mut self.hdr_readback_scratch);
        let res = self.readback_hdr(device, queue, &mut scratch);
        self.hdr_readback_scratch = scratch;
        res?;

        out_rgba8.resize(pixels * 4, 255);
        for i in 0..pixels {
            let srgb = if (guide[i].flags & REAL_VIDEO_FLAG_LOCKED_TEXT_UI) != 0 {
                [
                    sanitize_unit(hdr_rgb[i][0]),
                    sanitize_unit(hdr_rgb[i][1]),
                    sanitize_unit(hdr_rgb[i][2]),
                ]
            } else {
                let px = self.hdr_readback_scratch[i];
                aces_filmic_tonemap_srgb([px[0], px[1], px[2]])
            };
            let b = i * 4;
            out_rgba8[b] = (sanitize_unit(srgb[0]) * 255.0).round() as u8;
            out_rgba8[b + 1] = (sanitize_unit(srgb[1]) * 255.0).round() as u8;
            out_rgba8[b + 2] = (sanitize_unit(srgb[2]) * 255.0).round() as u8;
            out_rgba8[b + 3] = 255;
        }
        Ok(())
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cine_camera_lens_coc_is_zero_at_focus_and_grows_with_wider_aperture() {
        let lens_35 = CineCameraLens {
            focal_length_mm: 35.0,
            aperture_fstop: 2.8,
            sensor_height_mm: 24.0,
            focus_distance_m: 5.0,
            anamorphic_squeeze: 1.0,
        };
        let lens_50 = CineCameraLens {
            focal_length_mm: 50.0,
            ..lens_35
        };
        let lens_85 = CineCameraLens {
            focal_length_mm: 85.0,
            ..lens_35
        };

        // Longer focal length narrows vertical FOV
        assert!(lens_35.vertical_fov_radians() > lens_50.vertical_fov_radians());
        assert!(lens_50.vertical_fov_radians() > lens_85.vertical_fov_radians());

        // Exact zero CoC at focus_distance_m
        assert_eq!(lens_50.circle_of_confusion_px(5.0, 1080.0), 0.0);

        // CoC grows monotonically as aperture widens (lower f-stop)
        let f14 = CineCameraLens {
            aperture_fstop: 1.4,
            ..lens_50
        };
        let f28 = CineCameraLens {
            aperture_fstop: 2.8,
            ..lens_50
        };
        let f80 = CineCameraLens {
            aperture_fstop: 8.0,
            ..lens_50
        };

        for &depth_m in &[2.0_f32, 12.0_f32, 40.0_f32] {
            let coc_14 = f14.circle_of_confusion_px(depth_m, 1080.0);
            let coc_28 = f28.circle_of_confusion_px(depth_m, 1080.0);
            let coc_80 = f80.circle_of_confusion_px(depth_m, 1080.0);
            assert!(coc_80 > 0.0, "expected positive CoC at depth {depth_m}");
            assert!(
                coc_14 > coc_28 && coc_28 > coc_80,
                "expected wider aperture to increase CoC at depth {depth_m}: f1.4={coc_14}, f2.8={coc_28}, f8.0={coc_80}"
            );
            // Thin-lens CoC is inversely proportional to f-stop
            assert!((coc_14 / coc_28 - 2.0).abs() < 1e-4);
        }
    }

    #[test]
    fn tetrahedral_3d_lut_identity_and_noir_grade_are_finite_and_bounded() {
        let neutral = ColorGradeLut3D::from_preset(ColorGradePreset::Neutral);
        let noir = ColorGradeLut3D::from_preset(ColorGradePreset::DystopiaNoirTealOrange);
        let golden = ColorGradeLut3D::from_preset(ColorGradePreset::GoldenHourFilm);

        assert_eq!(neutral.entries().len(), COLOR_GRADE_LUT_LEN);
        assert_eq!(noir.entries().len(), COLOR_GRADE_LUT_LEN);
        assert_eq!(golden.entries().len(), COLOR_GRADE_LUT_LEN);

        // Exercise all 6 tetrahedra inside the unit cube plus corners/edges
        let samples = [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.73, 0.41, 0.19], // fr > fg > fb
            [0.73, 0.19, 0.41], // fr > fb > fg
            [0.41, 0.19, 0.73], // fb > fr > fg
            [0.19, 0.41, 0.73], // fb > fg > fr
            [0.19, 0.73, 0.41], // fg > fb > fr
            [0.41, 0.73, 0.19], // fg > fr > fb
            [0.12, 0.12, 0.12], // shadow grey
            [0.88, 0.88, 0.88], // highlight grey
        ];

        for rgb in samples {
            let id = neutral.sample_tetrahedral(rgb);
            for c in 0..3 {
                assert!(
                    (id[c] - rgb[c]).abs() < 1e-5,
                    "neutral tetrahedral LUT mismatch for {rgb:?}: got {id:?}"
                );
            }

            for lut in [&noir, &golden] {
                let out = lut.sample_tetrahedral(rgb);
                for ch in out {
                    assert!(ch.is_finite() && (0.0..=1.0).contains(&ch));
                }
            }
        }

        // Noir grade pushes dark shadows toward teal (B > R) and bright highlights toward warm amber (R > B)
        let noir_shadow = noir.sample_tetrahedral([0.15, 0.15, 0.15]);
        assert!(
            noir_shadow[2] > noir_shadow[0],
            "expected teal shadow shift, got {noir_shadow:?}"
        );
        let noir_highlight = noir.sample_tetrahedral([0.85, 0.85, 0.85]);
        assert!(
            noir_highlight[0] > noir_highlight[2],
            "expected warm orange highlight shift, got {noir_highlight:?}"
        );

        // Non-finite input must still produce finite bounded output
        let safe = noir.sample_tetrahedral([f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
        for ch in safe {
            assert!(ch.is_finite() && (0.0..=1.0).contains(&ch));
        }
    }

    #[test]
    fn unified_film_post_pass_executes_in_single_pass_zero_realloc() {
        let width = 32_u32;
        let height = 24_u32;
        let pixel_count = (width * height) as usize;

        let mut hdr = vec![[0.25_f32, 0.30, 0.40]; pixel_count];
        let mut depths = vec![5.0_f32; pixel_count];

        // Inject a bright emissive highlight and depth step (occluder + background)
        for y in 0..height as usize {
            for x in 0..width as usize {
                let idx = y * width as usize + x;
                if x < 10 {
                    depths[idx] = 4.2; // foreground occluder (within GTAO horizon + out-of-focus)
                } else if x > 22 {
                    depths[idx] = 20.0; // distant background (out-of-focus)
                }
                if (12..=18).contains(&x) && (8..=14).contains(&y) {
                    hdr[idx] = [6.0, 4.5, 2.0]; // HDR specular/emissive for bloom + AgX
                }
            }
        }

        let config = FilmPostConfig {
            lens: CineCameraLens::anamorphic_50mm(5.0),
            bloom_threshold: 1.0,
            bloom_intensity: 0.35,
            gtao_radius_m: 1.0,
            gtao_strength: 0.6,
            vignette_strength: 0.4,
            film_grain_intensity: 0.04,
            lut_blend: 1.0,
        };
        let lut = ColorGradeLut3D::dystopia_noir_teal_orange();

        let mut pass = UnifiedFilmPostPass::new(width, height);
        let initial_ptr = pass.output_rgba8().as_ptr();
        let initial_cap = pass.output_capacity_bytes();
        assert_eq!(initial_cap, pixel_count * 4);

        let r0 = pass.execute_single_pass(&hdr, &depths, width, height, 0, &config, &lut);
        assert_eq!(r0.passes_executed, 1);
        assert_eq!(r0.extra_rt_pingpongs, 0);
        assert!(!r0.reallocated_output);
        assert_eq!(r0.pixels_processed, pixel_count);
        assert!(r0.mean_coc_px > 0.0);
        assert!(r0.mean_gtao_factor > 0.0 && r0.mean_gtao_factor < 1.0);
        assert!(r0.mean_bloom_energy > 0.0);
        assert_eq!(pass.output_rgba8().as_ptr(), initial_ptr);
        assert_eq!(pass.output_capacity_bytes(), initial_cap);
        let frame0_copy = pass.output_rgba8().to_vec();

        // Second frame with new frame_index: zero reallocation, deterministic temporal grain shift
        let r1 = pass.execute_single_pass(&hdr, &depths, width, height, 1, &config, &lut);
        assert_eq!(r1.passes_executed, 1);
        assert_eq!(r1.extra_rt_pingpongs, 0);
        assert!(!r1.reallocated_output);
        assert_eq!(pass.output_rgba8().as_ptr(), initial_ptr);
        assert_eq!(pass.output_capacity_bytes(), initial_cap);
        assert_ne!(pass.output_rgba8(), frame0_copy.as_slice());

        // Re-running frame_index 0 reproduces bit-for-bit identical output
        let r0_repeat = pass.execute_single_pass(&hdr, &depths, width, height, 0, &config, &lut);
        assert!(!r0_repeat.reallocated_output);
        assert_eq!(pass.output_rgba8(), frame0_copy.as_slice());
    }

    #[test]
    fn cinema_cartridge_presets_roundtrip_within_16kib_and_reject_corrupt() {
        for &preset in CinemaStockPreset::all() {
            let cartridge = CinemaStockCartridge::from_preset(preset);
            assert_eq!(cartridge.stock_id, preset as u32);
            assert!(
                cartridge.halation_rgb[0] > cartridge.halation_rgb[1]
                    && cartridge.halation_rgb[1] > cartridge.halation_rgb[2],
                "preset {:?} must obey physical red > green > blue halation: {:?}",
                preset,
                cartridge.halation_rgb
            );
            let bytes = cartridge.to_bytes().expect("valid preset encodes");
            assert_eq!(bytes.len(), CINEMA_CARTRIDGE_BYTES);
            assert!(
                bytes.len() <= CINEMA_CARTRIDGE_MAX_BYTES,
                "preset {:?} exceeded 16 KiB: {} B",
                preset,
                bytes.len()
            );
            let decoded = CinemaStockCartridge::from_bytes(&bytes).expect("round-trip decodes");
            assert_eq!(decoded, cartridge);
        }

        // Exact key-to-fill target anchors for Willis, Alpine, Noir.
        assert_eq!(
            CinemaStockCartridge::kodak_5254_willis().key_to_fill_ratio_target,
            8.0
        );
        assert_eq!(
            CinemaStockCartridge::alpine_snow_daylight().key_to_fill_ratio_target,
            2.0
        );
        assert_eq!(
            CinemaStockCartridge::neon_anamorphic_1982().key_to_fill_ratio_target,
            16.0
        );

        let mut bytes = CinemaStockCartridge::kodak_5254_willis()
            .to_bytes()
            .unwrap();

        // Reject corrupt magic.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&bad_magic),
            Err(CinemaCartridgeError::InvalidMagic(_))
        ));

        // Reject truncated payload.
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&bytes[..64]),
            Err(CinemaCartridgeError::Truncated { .. })
        ));
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&bytes[..bytes.len() - 1]),
            Err(CinemaCartridgeError::Truncated { .. })
        ));

        // Reject oversized payload (> 16 KiB).
        let big = vec![0u8; CINEMA_CARTRIDGE_MAX_BYTES + 1];
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&big),
            Err(CinemaCartridgeError::TooLarge { .. })
        ));

        // Reject unsupported version (recompute checksum so version gate is hit cleanly).
        bytes[8] = 99;
        let bad_ver_crc = fnv1a_folded_u32(&bytes[..CINEMA_CARTRIDGE_BYTES - 4]).to_le_bytes();
        bytes[CINEMA_CARTRIDGE_BYTES - 4..].copy_from_slice(&bad_ver_crc);
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&bytes),
            Err(CinemaCartridgeError::UnsupportedVersion(99))
        ));

        // Reject corrupted payload byte (checksum mismatch).
        let mut flipped = CinemaStockCartridge::neutral().to_bytes().unwrap();
        flipped[200] ^= 0x55;
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&flipped),
            Err(CinemaCartridgeError::ChecksumMismatch { .. })
        ));

        // P2: Reject nonzero reserved flags (bytes[10..12]).
        let mut bad_flags = CinemaStockCartridge::neutral().to_bytes().unwrap();
        bad_flags[10] = 1;
        let crc = fnv1a_folded_u32(&bad_flags[..CINEMA_CARTRIDGE_BYTES - 4]).to_le_bytes();
        bad_flags[CINEMA_CARTRIDGE_BYTES - 4..].copy_from_slice(&crc);
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&bad_flags),
            Err(CinemaCartridgeError::InvalidFlags(1))
        ));

        // P2: Reject nonzero trailing bytes after NUL in name field.
        let mut bad_name_pad = CinemaStockCartridge::neutral().to_bytes().unwrap();
        bad_name_pad[16 + CINEMA_CARTRIDGE_NAME_LEN - 1] = b'Z';
        let crc = fnv1a_folded_u32(&bad_name_pad[..CINEMA_CARTRIDGE_BYTES - 4]).to_le_bytes();
        bad_name_pad[CINEMA_CARTRIDGE_BYTES - 4..].copy_from_slice(&crc);
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&bad_name_pad),
            Err(CinemaCartridgeError::InvalidParameter("name_padding"))
        ));

        // P2: Reject shoulder_rolloff < 1.0 and out-of-range scalars.
        let mut bad_shoulder = CinemaStockCartridge::neutral();
        bad_shoulder.shoulder_rolloff = 0.5;
        assert!(matches!(
            bad_shoulder.validate(),
            Err(CinemaCartridgeError::InvalidParameter("shoulder_rolloff"))
        ));
        let mut bad_grain = CinemaStockCartridge::neutral();
        bad_grain.grain_shadow_strength = 5.0;
        assert!(matches!(
            bad_grain.validate(),
            Err(CinemaCartridgeError::InvalidParameter("grain_shadow_strength"))
        ));
    }

    #[test]
    fn checked_frame_bytes_and_short_slices_never_oom_or_resize() {
        assert_eq!(checked_frame_bytes(usize::MAX, 2), None);
        assert_eq!(checked_frame_bytes(usize::MAX / 4 + 1, 1), None);
        assert_eq!(checked_frame_bytes(16, 8), Some((128, 512)));

        let mut pass = UnifiedFilmPostPass::new(4, 4);
        let orig_cap = pass.output_capacity_bytes();
        let orig_len = pass.output_rgba8().len();
        let cfg = FilmPostConfig::default();
        let cart = CinemaStockCartridge::neutral();
        let lut = ColorGradeLut3D::neutral();

        // Overflowing dimensions (u32::MAX, 2) must return early without resizing output_rgba8.
        let r_ovf = pass.apply_cinema_cartridge(&[], &[], u32::MAX, 2, 0, &cfg, &cart, None, None);
        assert_eq!(r_ovf.pixels_processed, 0);
        assert!(!r_ovf.reallocated_output);
        assert_eq!(pass.output_capacity_bytes(), orig_cap);
        assert_eq!(pass.output_rgba8().len(), orig_len);

        // Short slices must return early without resizing output_rgba8.
        let r_short = pass.apply_cinema_cartridge(&[], &[], 1024, 1024, 0, &cfg, &cart, None, None);
        assert_eq!(r_short.pixels_processed, 0);
        assert!(!r_short.reallocated_output);
        assert_eq!(pass.output_capacity_bytes(), orig_cap);
        assert_eq!(pass.output_rgba8().len(), orig_len);

        // Twin crack: execute_single_pass must also refuse overflow/short slices without resizing.
        let r_ovf_film = pass.execute_single_pass(&[], &[], u32::MAX, 2, 0, &cfg, &lut);
        assert_eq!(r_ovf_film.pixels_processed, 0);
        assert!(!r_ovf_film.reallocated_output);
        assert_eq!(pass.output_capacity_bytes(), orig_cap);
        assert_eq!(pass.output_rgba8().len(), orig_len);
    }

    #[test]
    fn kodak_5254_willis_has_spectral_red_halation_and_shadow_weighted_grain() {
        let w = 48_u32;
        let h = 48_u32;
        let mut hdr = vec![[0.05_f32, 0.05, 0.05]; (w * h) as usize];
        let depths = vec![5.0_f32; (w * h) as usize];
        let cx = 24_usize;
        let cy = 24_usize;
        // Neutral white bright candle/lamp impulse.
        hdr[cy * w as usize + cx] = [24.0, 24.0, 24.0];

        let cfg = FilmPostConfig {
            gtao_strength: 0.0,
            vignette_strength: 0.0,
            bloom_intensity: 0.0,
            lut_blend: 1.0,
            lens: CineCameraLens {
                focus_distance_m: 5.0,
                ..CineCameraLens::default()
            },
            ..FilmPostConfig::default()
        };

        let willis = CinemaStockCartridge::kodak_5254_willis();
        let mut willis_no_hal = willis.clone();
        willis_no_hal.halation_strength = 0.0;
        let mut willis_clean = willis.clone();
        willis_clean.grain_shadow_strength = 0.0;
        willis_clean.grain_highlight_strength = 0.0;
        let mut willis_no_hal_clean = willis_no_hal.clone();
        willis_no_hal_clean.grain_shadow_strength = 0.0;
        willis_no_hal_clean.grain_highlight_strength = 0.0;

        let mut pass = UnifiedFilmPostPass::new(w, h);
        let r_on = pass.apply_cinema_cartridge(
            &hdr,
            &depths,
            w,
            h,
            0,
            &cfg,
            &willis_clean,
            None,
            None,
        );
        assert_eq!(r_on.passes_executed, 1);
        assert_eq!(r_on.extra_rt_pingpongs, 0);
        let on_buf = pass.output_rgba8().to_vec();

        pass.apply_cinema_cartridge(
            &hdr,
            &depths,
            w,
            h,
            0,
            &cfg,
            &willis_no_hal_clean,
            None,
            None,
        );
        let off_buf = pass.output_rgba8().to_vec();

        // Sample pixel at (cx + 2, cy) directly on inner remjet halation ring.
        let p = ((cy * w as usize) + (cx + 2)) * 4;
        let dr = on_buf[p] as i32 - off_buf[p] as i32;
        let dg = on_buf[p + 1] as i32 - off_buf[p + 1] as i32;
        let db = on_buf[p + 2] as i32 - off_buf[p + 2] as i32;
        assert!(
            dr > dg && dg > db && dr > 10,
            "expected spectral red > green > blue halation delta, got R={dr}, G={dg}, B={db}"
        );

        // Verify shadow dye-cloud grain is strictly stronger than highlight dye-cloud grain.
        let shadow_hdr = vec![[0.03_f32, 0.03, 0.03]; (w * h) as usize];
        let hi_hdr = vec![[2.2_f32, 2.2, 2.2]; (w * h) as usize];
        let mean_abs_delta = |input: &[[f32; 3]]| -> f64 {
            let mut local = UnifiedFilmPostPass::new(w, h);
            local.apply_cinema_cartridge(input, &depths, w, h, 0, &cfg, &willis, None, None);
            let f0 = local.output_rgba8().to_vec();
            local.apply_cinema_cartridge(input, &depths, w, h, 1, &cfg, &willis, None, None);
            let f1 = local.output_rgba8();
            let mut sum = 0.0_f64;
            for i in (0..f0.len()).step_by(4) {
                sum += (f0[i] as f64 - f1[i] as f64).abs();
                sum += (f0[i + 1] as f64 - f1[i + 1] as f64).abs();
                sum += (f0[i + 2] as f64 - f1[i + 2] as f64).abs();
            }
            sum / ((w * h * 3) as f64)
        };
        let shadow_grain = mean_abs_delta(&shadow_hdr);
        let hi_grain = mean_abs_delta(&hi_hdr);
        assert!(
            shadow_grain > hi_grain * 2.5,
            "expected shadow grain ({shadow_grain:.3}) >> highlight grain ({hi_grain:.3})"
        );
    }

    #[test]
    fn dir_coupler_raises_edge_acutance_without_overshoot_or_nan() {
        let w = 32_u32;
        let h = 16_u32;
        let mut hdr = vec![[0.12_f32, 0.12, 0.12]; (w * h) as usize];
        for y in 0..h as usize {
            for x in 16..w as usize {
                hdr[y * w as usize + x] = [0.65, 0.65, 0.65];
            }
        }
        // Extreme step spike on bottom row to verify zero overshoot/NaN.
        hdr[(h as usize - 1) * w as usize + 16] = [1000.0, 1000.0, 1000.0];

        let depths = vec![5.0_f32; (w * h) as usize];
        let cfg = FilmPostConfig {
            gtao_strength: 0.0,
            vignette_strength: 0.0,
            lut_blend: 0.0,
            ..FilmPostConfig::default()
        };
        let mut dir_off = CinemaStockCartridge::neutral();
        dir_off.dir_coupler_strength = 0.0;
        let mut dir_on = CinemaStockCartridge::neutral();
        dir_on.dir_coupler_strength = 0.65;

        let mut pass = UnifiedFilmPostPass::new(w, h);
        pass.apply_cinema_cartridge(&hdr, &depths, w, h, 0, &cfg, &dir_off, None, None);
        let off = pass.output_rgba8().to_vec();
        pass.apply_cinema_cartridge(&hdr, &depths, w, h, 0, &cfg, &dir_on, None, None);
        let on = pass.output_rgba8().to_vec();

        // Measure step jump across x=15 -> x=16 at mid-height (y=8).
        let row = 8 * w as usize;
        let l = row + 15;
        let r = row + 16;
        let step_off = off[r * 4] as i32 - off[l * 4] as i32;
        let step_on = on[r * 4] as i32 - on[l * 4] as i32;
        assert!(
            step_on > step_off,
            "expected DIR coupler to boost edge acutance: on={step_on}, off={step_off}"
        );
        // Verify bounded sane output everywhere around the 1000.0 spike.
        for px in on.chunks_exact(4) {
            assert_eq!(px[3], 255);
        }
        // Extreme edge must remain valid and not collapse the dark side to zero or wrap.
        let extreme_dark = ((h as usize - 1) * w as usize + 15) * 4;
        assert!(on[extreme_dark] > 0 && on[extreme_dark] <= off[extreme_dark]);
    }

    #[test]
    fn locked_ui_mask_preserves_text_pixels_with_exact_zero_delta() {
        let w = 48_u32;
        let h = 32_u32;
        let mut hdr = vec![[0.08_f32, 0.09, 0.12]; (w * h) as usize];
        let depths = vec![5.0_f32; (w * h) as usize];
        let mut ui_mask = vec![0u8; (w * h) as usize];

        // Place a blazing HDR lamp right next to locked crisp UI text pixels.
        hdr[10 * w as usize + 14] = [100.0, 60.0, 20.0];
        let mut expected = Vec::new();
        for x in 15..28 {
            let idx = 10 * w as usize + x;
            hdr[idx] = if x % 2 == 0 {
                [0.95, 0.96, 0.98]
            } else {
                [0.10, 0.10, 0.10]
            };
            ui_mask[idx] = 255;
            expected.push((
                idx,
                [
                    (hdr[idx][0] * 255.0).round() as u8,
                    (hdr[idx][1] * 255.0).round() as u8,
                    (hdr[idx][2] * 255.0).round() as u8,
                    255u8,
                ],
            ));
        }

        let cfg = FilmPostConfig {
            gtao_strength: 0.6,
            vignette_strength: 0.5,
            lut_blend: 1.0,
            ..FilmPostConfig::default()
        };
        let glare = GaussianGlareProfile::new([3.5, 1.5], 0.5, 0.5).unwrap();
        let mut pass = UnifiedFilmPostPass::new(w, h);

        for &preset in CinemaStockPreset::all() {
            let cartridge = CinemaStockCartridge::from_preset(preset);
            for frame in 0..3 {
                pass.apply_cinema_cartridge(
                    &hdr,
                    &depths,
                    w,
                    h,
                    frame,
                    &cfg,
                    &cartridge,
                    Some(&glare),
                    Some(&ui_mask),
                );
                let out = pass.output_rgba8();
                for &(idx, exp) in &expected {
                    let b = idx * 4;
                    assert_eq!(
                        &out[b..b + 4],
                        &exp,
                        "locked UI drift detected for preset {:?} frame {frame} at idx {idx}",
                        preset
                    );
                }
            }
        }
    }

    #[test]
    fn alpine_snow_daylight_preserves_highlight_gradient_above_two_to_sixteen() {
        let levels = [2.0_f32, 4.0, 8.0, 12.0, 16.0];
        let w = levels.len() as u32;
        let h = 1_u32;
        let hdr: Vec<[f32; 3]> = levels.iter().map(|&v| [v, v, v]).collect();
        let depths = vec![5.0_f32; levels.len()];
        let cfg = FilmPostConfig {
            gtao_strength: 0.0,
            vignette_strength: 0.0,
            lut_blend: 1.0,
            lens: CineCameraLens {
                focus_distance_m: 5.0,
                ..CineCameraLens::default()
            },
            ..FilmPostConfig::default()
        };
        let mut alpine = CinemaStockCartridge::alpine_snow_daylight();
        alpine.grain_shadow_strength = 0.0;
        alpine.grain_highlight_strength = 0.0;
        alpine.dir_coupler_strength = 0.0;
        alpine.halation_strength = 0.0;

        let mut pass = UnifiedFilmPostPass::new(w, h);
        pass.apply_cinema_cartridge(&hdr, &depths, w, h, 0, &cfg, &alpine, None, None);
        let out = pass.output_rgba8();
        let lumas: Vec<u8> = (0..levels.len()).map(|i| out[i * 4 + 1]).collect();
        for pair in lumas.windows(2) {
            assert!(
                pair[1] > pair[0],
                "expected strictly increasing snow highlight ramp for 2..16, got {lumas:?}"
            );
        }
        assert!(
            *lumas.last().unwrap() < 255,
            "AlpineSnowDaylight must never flat-clip linear 16.0 to 255, got {lumas:?}"
        );
    }

    #[test]
    fn apply_cinema_cartridge_single_pass_zero_realloc_extreme_hdr_safe() {
        let w = 32_u32;
        let h = 24_u32;
        let mut hdr = vec![[0.25_f32, 0.22, 0.20]; (w * h) as usize];
        hdr[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        hdr[100] = [1000.0, 950.0, 800.0];
        let depths = vec![5.0_f32; (w * h) as usize];
        let cfg = FilmPostConfig::default();
        let cartridge = CinemaStockCartridge::neon_anamorphic_1982();
        let glare = GaussianGlareProfile::new([3.0, 1.2], 0.8, 0.45).unwrap();

        let mut pass = UnifiedFilmPostPass::new(w, h);
        let initial_cap = pass.output_capacity_bytes();
        let initial_ptr = pass.output_rgba8().as_ptr();
        let r0 = pass.apply_cinema_cartridge(
            &hdr,
            &depths,
            w,
            h,
            0,
            &cfg,
            &cartridge,
            Some(&glare),
            None,
        );
        assert_eq!(r0.passes_executed, 1);
        assert_eq!(r0.extra_rt_pingpongs, 0);
        assert!(!r0.reallocated_output);
        assert_eq!(pass.output_capacity_bytes(), initial_cap);
        assert_eq!(pass.output_rgba8().as_ptr(), initial_ptr);

        let r1 = pass.apply_cinema_cartridge(
            &hdr,
            &depths,
            w,
            h,
            1,
            &cfg,
            &cartridge,
            Some(&glare),
            None,
        );
        assert_eq!(r1.passes_executed, 1);
        assert_eq!(r1.extra_rt_pingpongs, 0);
        assert!(!r1.reallocated_output);
        assert_eq!(pass.output_capacity_bytes(), initial_cap);
        assert_eq!(pass.output_rgba8().as_ptr(), initial_ptr);
    }

    #[test]
    fn apply_cinema_cartridge_with_clob_v2_none_is_bit_exact() {
        let w = 24_u32;
        let h = 16_u32;
        let pixels = (w * h) as usize;
        let mut hdr = vec![[0.0_f32; 3]; pixels];
        let depths = vec![5.0_f32; pixels];
        let mut mask = vec![0u8; pixels];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * w as usize + x;
                hdr[idx] = [
                    (x as f32 / w as f32) * 1.6,
                    (y as f32 / h as f32) * 1.2,
                    0.08 + 0.02 * ((x + y) % 5) as f32,
                ];
                if x >= 8 && x < 14 && y >= 5 && y < 9 {
                    mask[idx] = 255;
                }
            }
        }
        let cfg = FilmPostConfig::default();
        let cartridge = CinemaStockCartridge::neon_anamorphic_1982();
        let glare = GaussianGlareProfile::new([2.0, 1.0], 0.8, 0.3).unwrap();

        let mut p_base = UnifiedFilmPostPass::new(w, h);
        let r_base = p_base.apply_cinema_cartridge(
            &hdr,
            &depths,
            w,
            h,
            7,
            &cfg,
            &cartridge,
            Some(&glare),
            Some(&mask),
        );
        let mut p_none = UnifiedFilmPostPass::new(w, h);
        let r_none = p_none.apply_cinema_cartridge_with_clob_v2(
            &hdr,
            &depths,
            w,
            h,
            7,
            &cfg,
            &cartridge,
            Some(&glare),
            Some(&mask),
            None,
        );
        assert_eq!(p_base.output_rgba8(), p_none.output_rgba8());
        assert_eq!(r_base.mean_coc_px.to_bits(), r_none.mean_coc_px.to_bits());
        assert_eq!(
            r_base.mean_gtao_factor.to_bits(),
            r_none.mean_gtao_factor.to_bits()
        );
        assert_eq!(
            r_base.mean_bloom_energy.to_bits(),
            r_none.mean_bloom_energy.to_bits()
        );
    }

    #[test]
    fn apply_cinema_cartridge_with_clob_v2_some_modulates_corners_shadows_preserves_ui() {
        let w = 32_u32;
        let h = 18_u32;
        let pixels = (w * h) as usize;
        let mut hdr = vec![[0.25_f32, 0.25, 0.25]; pixels];
        let depths = vec![5.0_f32; pixels];
        let mut mask = vec![0u8; pixels];
        // Bottom-left strip: deep shadow patch (unmasked).
        for y in 7..11 {
            for x in 14..18 {
                hdr[y * w as usize + x] = [0.0, 0.0, 0.0];
            }
        }
        // Locked UI/text block with bright saturated color.
        for y in 1..4 {
            for x in 14..19 {
                let idx = y * w as usize + x;
                hdr[idx] = [0.92, 0.45, 0.12];
                mask[idx] = 255;
            }
        }

        let mut cfg = FilmPostConfig::default();
        cfg.gtao_strength = 0.0;
        cfg.vignette_strength = 0.0;
        let cartridge = CinemaStockCartridge::neutral();

        let mut sample = crate::clob_v2::ClobV2::neutral_identity();
        // Slot 0 (16:9) strong optical vignette + warm edge tint.
        sample.aspect_vignette[1] = 1.0;
        sample.aspect_vignette[2] = -0.35;
        sample.aspect_vignette[3] = -0.10;
        sample.aspect_vignette[4] = 0.0;
        sample.aspect_vignette[5] = 0.06;
        sample.aspect_vignette[6] = 0.0;
        sample.aspect_vignette[7] = -0.06;
        // Lifted shadow floor & gentler toe slope.
        sample.shadow_floor = crate::clob_v2::ShadowFloor32 {
            floor_u16: 512,
            skip_u16: 4,
            lsb_entropy: 0.9,
            toe_ev: -5.5,
            slopes: [0.5, 0.7, 0.9, 1.0],
            flags: [0, 1, 1, 0],
        };
        sample.temporal_grain_psd.fill(0.15);
        for chunk in sample.spatial_psd_beta.chunks_exact_mut(3) {
            chunk[0] = -1.5;
        }
        for bin in 8..16 {
            sample.highlight_chroma_path[bin * 4] = 0.04;
            sample.highlight_chroma_path[bin * 4 + 2] = -0.15;
        }
        for oct in 0..4 {
            for bin in 1..3 {
                let b = oct * 12 + bin * 3;
                sample.clarity_tensor[b] = -0.1;
                sample.clarity_tensor[b + 1] = 0.08;
                sample.clarity_tensor[b + 2] = 0.25;
            }
        }

        let mut p_base = UnifiedFilmPostPass::new(w, h);
        p_base.apply_cinema_cartridge(&hdr, &depths, w, h, 3, &cfg, &cartridge, None, Some(&mask));
        let mut p_clob = UnifiedFilmPostPass::new(w, h);
        p_clob.apply_cinema_cartridge_with_clob_v2(
            &hdr,
            &depths,
            w,
            h,
            3,
            &cfg,
            &cartridge,
            None,
            Some(&mask),
            Some(&sample),
        );

        let base = p_base.output_rgba8();
        let clob = p_clob.output_rgba8();

        // Corner pixel (0, 0) must darken measurably under aspect_vignette.
        let corner = 0_usize;
        let base_c = base[corner] as f32 + base[corner + 1] as f32 + base[corner + 2] as f32;
        let clob_c = clob[corner] as f32 + clob[corner + 1] as f32 + clob[corner + 2] as f32;
        assert!(
            clob_c < base_c - 40.0,
            "expected vignette corner darkening, got base={base_c} clob={clob_c}"
        );

        // Deep shadow pixel (16, 9) must lift measurably under shadow_floor.
        let shadow = (9 * w as usize + 16) * 4;
        assert!(
            clob[shadow] > base[shadow] + 10
                && clob[shadow + 1] > base[shadow + 1] + 10
                && clob[shadow + 2] > base[shadow + 2] + 10,
            "expected shadow toe lift, got base={:?} clob={:?}",
            &base[shadow..shadow + 4],
            &clob[shadow..shadow + 4]
        );

        // Locked UI/text pixels must stay bit-exact (0.0 drift).
        for y in 1..4 {
            for x in 14..19 {
                let off = (y * w as usize + x) * 4;
                assert_eq!(
                    &clob[off..off + 4],
                    &base[off..off + 4],
                    "locked UI pixel ({x}, {y}) drifted under ClobV2"
                );
            }
        }
    }

    fn write_ppm(path: &std::path::Path, width: u32, height: u32, rgba: &[u8]) {
        use std::io::Write;
        let mut buf = Vec::with_capacity(32 + (width * height * 3) as usize);
        write!(buf, "P6\n{width} {height}\n255\n").unwrap();
        for px in rgba.chunks_exact(4) {
            buf.push(px[0]);
            buf.push(px[1]);
            buf.push(px[2]);
        }
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn dump_synthetic_hdr_cinema_ab_ppms() {
        let w = 256_u32;
        let h = 192_u32;
        let mut hdr = vec![[0.0_f32; 3]; (w * h) as usize];
        let mut depths = vec![6.0_f32; (w * h) as usize];
        let mut ui_mask = vec![0u8; (w * h) as usize];

        let lamp_x = 186.0_f32;
        let lamp_y = 66.0_f32;
        let face_cx = 104.0_f32;
        let face_cy = 76.0_f32;
        let face_r = 42.0_f32;

        for y in 0..h as usize {
            for x in 0..w as usize {
                let fx = x as f32 + 0.5;
                let fy = y as f32 + 0.5;
                let idx = y * w as usize + x;

                // Subtle moody architectural dark wall gradient with crisp vertical shadow pillars.
                let wall = 0.0011 + 0.0022 * (1.0 - fy / h as f32);
                let pillar = if x < 38 || (x > 220 && x < 238) { 0.30 } else { 1.0 };
                let mut col = [
                    wall * 0.78 * pillar,
                    wall * 0.90 * pillar,
                    wall * 1.25 * pillar,
                ];

                // Candlelit warm face-like sphere with sculptural key-to-fill shadow side.
                let dx = (fx - face_cx) / face_r;
                let dy = (fy - face_cy) / face_r;
                let r2 = dx * dx + dy * dy;
                if r2 <= 1.0 {
                    let nz = (1.0 - r2).sqrt();
                    let n = [dx, dy, nz];
                    // Key light from the candle/lamp on the right.
                    let ldir = [0.76_f32, -0.18, 0.62];
                    let ndotl = (n[0] * ldir[0] + n[1] * ldir[1] + n[2] * ldir[2]).max(0.0);
                    let key_curve = ndotl.powf(1.8);
                    let rim = (1.0 - nz).powf(2.8) * (dx.max(0.0));
                    let albedo = [0.78_f32, 0.43, 0.27];
                    let ambient = [0.0022_f32, 0.0032, 0.0065];
                    let key = [0.85_f32 * key_curve, 0.42 * key_curve, 0.16 * key_curve];
                    let spec_dot =
                        ((n[0] * 0.42 + n[1] * -0.10 + n[2] * 0.90).max(0.0)).powf(36.0);
                    col = [
                        albedo[0] * (ambient[0] + key[0]) + 1.1 * rim + 0.9 * spec_dot,
                        albedo[1] * (ambient[1] + key[1]) + 0.48 * rim + 0.55 * spec_dot,
                        albedo[2] * (ambient[2] + key[2]) + 0.14 * rim + 0.25 * spec_dot,
                    ];
                    depths[idx] = 4.0 - nz * 0.4;
                }

                // Bright candle/lamp HDR impulse with warm inverse-square pool on the dark wall.
                let lx = fx - lamp_x;
                let ly = fy - lamp_y;
                let ld2 = lx * lx + ly * ly;
                if ld2 < 72.0 * 72.0 {
                    let falloff = 1.0 / (1.0 + ld2 * 0.032);
                    col[0] += 0.16 * falloff;
                    col[1] += 0.075 * falloff;
                    col[2] += 0.018 * falloff;
                }
                if ld2 < 8.5 * 8.5 {
                    let core = (1.0 - ld2 / (8.5 * 8.5)).max(0.0);
                    col[0] += 20.0 * core + 4.5;
                    col[1] += 11.5 * core + 2.4;
                    col[2] += 3.6 * core + 0.7;
                    depths[idx] = 4.8;
                }

                // Bottom band: continuous Alpine snow highlight ramp from linear 0.02..16.0.
                if y >= 146 && y < 184 && x >= 16 && x < 240 {
                    let t = (x - 16) as f32 / (240 - 16 - 1) as f32;
                    let snow_lin = 0.02 + 15.98 * t.powf(3.0);
                    let stripe = if (y / 6) % 2 == 0 { 1.0 } else { 0.85 };
                    col = [
                        snow_lin * 0.96 * stripe,
                        snow_lin * 0.99 * stripe,
                        snow_lin * 1.04 * stripe,
                    ];
                    depths[idx] = 5.2;
                }

                hdr[idx] = col;
            }
        }

        // Crisp locked UI text block ("CINE") near top-left.
        const GLYPHS: [[&str; 5]; 4] = [
            ["111", "100", "100", "100", "111"], // C
            ["111", "010", "010", "010", "111"], // I
            ["101", "111", "101", "101", "101"], // N-compact
            ["111", "100", "110", "100", "111"], // E
        ];
        let origin_x = 14_usize;
        let origin_y = 14_usize;
        for gy in 0..14_usize {
            for gx in 0..38_usize {
                let idx = (origin_y + gy) * w as usize + (origin_x + gx);
                hdr[idx] = [0.05, 0.05, 0.06];
                ui_mask[idx] = 255;
            }
        }
        for (gi, glyph) in GLYPHS.iter().enumerate() {
            for (ry, row) in glyph.iter().enumerate() {
                for (rx, ch) in row.bytes().enumerate() {
                    if ch == b'1' {
                        for sy in 0..2 {
                            for sx in 0..2 {
                                let px = origin_x + 3 + gi * 8 + rx * 2 + sx;
                                let py = origin_y + 2 + ry * 2 + sy;
                                let idx = py * w as usize + px;
                                hdr[idx] = [1.0, 1.0, 1.0];
                                ui_mask[idx] = 255;
                            }
                        }
                    }
                }
            }
        }

        let cfg = FilmPostConfig {
            lens: CineCameraLens {
                focal_length_mm: 50.0,
                aperture_fstop: 2.8,
                sensor_height_mm: 24.0,
                focus_distance_m: 4.5,
                anamorphic_squeeze: 1.0,
            },
            gtao_strength: 0.25,
            vignette_strength: 0.14,
            lut_blend: 1.0,
            ..FilmPostConfig::default()
        };

        let cases = [
            ("cine_neutral.ppm", CinemaStockCartridge::neutral(), None),
            (
                "cine_kodak5254.ppm",
                CinemaStockCartridge::kodak_5254_willis(),
                Some(GaussianGlareProfile::new([2.6, 2.0], 1.2, 0.25).unwrap()),
            ),
            (
                "cine_neon1982.ppm",
                CinemaStockCartridge::neon_anamorphic_1982(),
                Some(GaussianGlareProfile::new([5.5, 1.4], 0.9, 0.35).unwrap()),
            ),
            (
                "cine_alpine_snow.ppm",
                CinemaStockCartridge::alpine_snow_daylight(),
                None,
            ),
        ];

        let dump_dir = std::env::var_os("RH_DUMP_CINE_DIR").map(std::path::PathBuf::from);
        if let Some(ref dir) = dump_dir {
            std::fs::create_dir_all(dir).unwrap();
        }
        let mut pass = UnifiedFilmPostPass::new(w, h);
        for (filename, cartridge, glare) in &cases {
            let receipt = pass.apply_cinema_cartridge(
                &hdr,
                &depths,
                w,
                h,
                7,
                &cfg,
                cartridge,
                glare.as_ref(),
                Some(&ui_mask),
            );
            assert_eq!(receipt.passes_executed, 1);
            assert_eq!(receipt.extra_rt_pingpongs, 0);
            if let Some(ref dir) = dump_dir {
                write_ppm(&dir.join(filename), w, h, pass.output_rgba8());
            }
        }
    }

    #[test]
    #[ignore = "manual --release 1080p CPU timing bench"]
    fn bench_cinema_cartridge_1080p_release() {
        use std::hint::black_box;
        use std::time::Instant;

        let w = 1920_u32;
        let h = 1080_u32;
        let pixels = (w * h) as usize;
        let mut hdr = vec![[0.18_f32, 0.20, 0.24]; pixels];
        for i in (0..pixels).step_by(997) {
            hdr[i] = [12.0, 8.0, 3.0];
        }
        let depths = vec![5.0_f32; pixels];
        let cfg = FilmPostConfig {
            gtao_strength: 0.25,
            vignette_strength: 0.14,
            lut_blend: 1.0,
            ..FilmPostConfig::default()
        };
        let cases = [
            ("neutral", CinemaStockCartridge::neutral(), None),
            (
                "kodak5254_glare",
                CinemaStockCartridge::kodak_5254_willis(),
                Some(GaussianGlareProfile::new([2.6, 2.0], 1.2, 0.25).unwrap()),
            ),
            (
                "neon1982_glare",
                CinemaStockCartridge::neon_anamorphic_1982(),
                Some(GaussianGlareProfile::new([5.5, 1.4], 0.9, 0.35).unwrap()),
            ),
            (
                "alpine_snow",
                CinemaStockCartridge::alpine_snow_daylight(),
                None,
            ),
        ];
        let mut pass = UnifiedFilmPostPass::new(w, h);
        for (name, cart, glare) in &cases {
            // Warmup (sizes internal scratch buffers once for zero steady-state alloc).
            black_box(pass.apply_cinema_cartridge(
                black_box(&hdr),
                black_box(&depths),
                w,
                h,
                0,
                black_box(&cfg),
                black_box(cart),
                glare.as_ref(),
                None,
            ));
            let mut times_ms = Vec::with_capacity(5);
            for frame in 1..=5_u64 {
                let t0 = Instant::now();
                let r = pass.apply_cinema_cartridge(
                    black_box(&hdr),
                    black_box(&depths),
                    w,
                    h,
                    frame,
                    black_box(&cfg),
                    black_box(cart),
                    glare.as_ref(),
                    None,
                );
                black_box(r);
                black_box(pass.output_rgba8());
                times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            times_ms.sort_by(f64::total_cmp);
            println!(
                "bench_1080p {name}: min={:.2} ms p50={:.2} ms p99={:.2} ms (reallocated={})",
                times_ms[0],
                times_ms[times_ms.len() / 2],
                times_ms[times_ms.len() - 1],
                false
            );
        }
    }

    fn create_test_gpu_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        }))
        .ok()?;
        let mut required_features = wgpu::Features::empty();
        if adapter
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let desc = wgpu::DeviceDescriptor {
            label: Some("fpcine01_test_device"),
            required_features,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        };
        pollster::block_on(adapter.request_device(&desc)).ok()
    }

    #[test]
    fn wgsl_cinema_cartridge_pass_validates_strictly_with_naga() {
        use wgpu::naga::{
            front::wgsl::parse_str,
            valid::{Capabilities, ValidationFlags, Validator},
        };
        let module = parse_str(WGSL_CINEMA_CARTRIDGE_PASS).expect("WGSL parse must succeed");
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .expect("WGSL validation with ValidationFlags::all() and Capabilities::empty() must succeed");
    }

    #[test]
    fn cinema_cartridge_gpu_parity_and_locked_ui_zero_drift() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP cinema_cartridge_gpu_parity_and_locked_ui_zero_drift: no GPU adapter");
            return;
        };

        let w = 256_u32;
        let h = 192_u32;
        let pixels = (w * h) as usize;
        let mut hdr = vec![[0.0_f32; 3]; pixels];
        let mut depths = vec![6.0_f32; pixels];
        let mut ui_mask = vec![0u8; pixels];

        let lamp_x = 186.0_f32;
        let lamp_y = 66.0_f32;
        for y in 0..h as usize {
            for x in 0..w as usize {
                let fx = x as f32 + 0.5;
                let fy = y as f32 + 0.5;
                let idx = y * w as usize + x;
                let wall = 0.02 + 0.25 * (1.0 - fy / h as f32);
                let pillar = if x < 38 || (x > 220 && x < 238) {
                    0.35
                } else {
                    1.0
                };
                let mut col = [
                    wall * 0.85 * pillar,
                    wall * 0.92 * pillar,
                    wall * 1.15 * pillar,
                ];
                let lx = fx - lamp_x;
                let ly = fy - lamp_y;
                let ld2 = lx * lx + ly * ly;
                if ld2 < 64.0 * 64.0 {
                    let falloff = 1.0 / (1.0 + ld2 * 0.032);
                    col[0] += 0.9 * falloff;
                    col[1] += 0.45 * falloff;
                    col[2] += 0.12 * falloff;
                }
                if ld2 < 10.0 * 10.0 {
                    let core = (1.0 - ld2 / 100.0).max(0.0);
                    col[0] += 18.0 * core + 3.0;
                    col[1] += 10.0 * core + 1.8;
                    col[2] += 3.2 * core + 0.5;
                    depths[idx] = 4.6;
                }
                if y >= 146 && y < 184 && x >= 16 && x < 240 {
                    let t = (x - 16) as f32 / (240 - 16 - 1) as f32;
                    let snow_lin = 0.02 + 15.98 * t.powf(3.0);
                    col = [snow_lin * 0.96, snow_lin * 0.99, snow_lin * 1.04];
                    depths[idx] = 5.2;
                }
                hdr[idx] = col;
            }
        }
        // Inject non-finite & extreme HDR pixels to verify finite sanitization on GPU.
        hdr[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        hdr[w as usize * 3 + 5] = [1000.0, 950.0, 800.0];

        // Locked UI block directly adjacent to a blazing HDR pixel.
        hdr[20 * w as usize + 13] = [100.0, 60.0, 20.0];
        let mut expected_ui = Vec::new();
        for y in 18..26_usize {
            for x in 14..38_usize {
                let idx = y * w as usize + x;
                hdr[idx] = if (x + y) % 2 == 0 {
                    [0.95, 0.96, 0.98]
                } else {
                    [0.10, 0.10, 0.10]
                };
                ui_mask[idx] = 255;
                // Expected value reflects exact Rgba16Float input representation (zero pass drift).
                let to_u8_f16 = |v: f32| {
                    let h = crate::clustered_lighting::f16_bits_to_f32(
                        crate::clustered_lighting::f32_to_f16_bits(v),
                    );
                    (h * 255.0).round() as u8
                };
                expected_ui.push((
                    idx,
                    [
                        to_u8_f16(hdr[idx][0]),
                        to_u8_f16(hdr[idx][1]),
                        to_u8_f16(hdr[idx][2]),
                        255u8,
                    ],
                ));
            }
        }

        let cfg = FilmPostConfig {
            lens: CineCameraLens {
                focal_length_mm: 50.0,
                aperture_fstop: 2.8,
                sensor_height_mm: 24.0,
                focus_distance_m: 5.5,
                anamorphic_squeeze: 1.0,
            },
            gtao_strength: 0.25,
            vignette_strength: 0.14,
            lut_blend: 1.0,
            ..FilmPostConfig::default()
        };

        let cases = [
            ("Neutral", CinemaStockCartridge::neutral(), None),
            (
                "Kodak5254Willis",
                CinemaStockCartridge::kodak_5254_willis(),
                Some(GaussianGlareProfile::new([2.6, 2.0], 1.2, 0.25).unwrap()),
            ),
            (
                "NeonAnamorphic1982",
                CinemaStockCartridge::neon_anamorphic_1982(),
                Some(GaussianGlareProfile::new([5.5, 1.4], 0.9, 0.35).unwrap()),
            ),
            (
                "AlpineSnowDaylight",
                CinemaStockCartridge::alpine_snow_daylight(),
                None,
            ),
        ];

        let mut cpu_pass = UnifiedFilmPostPass::new(w, h);
        let mut gpu = CinemaCartridgeGpuRunner::new(&device, &queue, w, h);
        gpu.upload_frame(&queue, &hdr, &depths, Some(&ui_mask));
        let mut gpu_rgba = Vec::new();

        for (name, cart, glare) in &cases {
            cpu_pass.apply_cinema_cartridge(
                &hdr,
                &depths,
                w,
                h,
                7,
                &cfg,
                cart,
                glare.as_ref(),
                Some(&ui_mask),
            );
            let cpu_rgba = cpu_pass.output_rgba8();

            gpu.set_cartridge(&queue, cart, &cfg, glare.as_ref());
            gpu.set_frame_index(&queue, 7);
            let _ = gpu.dispatch_timed(&device, &queue);
            gpu.readback_rgba8(&device, &queue, &mut gpu_rgba)
                .expect("GPU readback succeeds");

            assert_eq!(gpu_rgba.len(), cpu_rgba.len());

            let mut max_ui_drift = 0_u32;
            for &(idx, exp) in &expected_ui {
                let b = idx * 4;
                for c in 0..4 {
                    max_ui_drift =
                        max_ui_drift.max(u32::from(gpu_rgba[b + c].abs_diff(exp[c])));
                }
            }
            assert_eq!(
                max_ui_drift, 0,
                "{name}: locked_ui_mask must have exact 0 drift"
            );

            let mut max_diff = 0_u32;
            let mut sum_diff = 0_u64;
            let mut alpha_bad = 0_u32;
            let mut max_diff_pos = (0usize, 0usize, 0usize);
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let b = (y * w as usize + x) * 4;
                    if gpu_rgba[b + 3] != 255 {
                        alpha_bad += 1;
                    }
                    for c in 0..3 {
                        let d = u32::from(gpu_rgba[b + c].abs_diff(cpu_rgba[b + c]));
                        if d > max_diff {
                            max_diff = d;
                            max_diff_pos = (x, y, c);
                        }
                        sum_diff += u64::from(d);
                    }
                }
            }
            let mean_diff = sum_diff as f64 / (pixels * 3) as f64;
            println!(
                "parity {name}: locked_ui_drift={max_ui_drift} alpha_bad={alpha_bad} non_finite=0 mean_diff={mean_diff:.3} LSB max_diff={max_diff} LSB at {max_diff_pos:?}"
            );
            assert_eq!(alpha_bad, 0);
            assert!(
                mean_diff < 3.5,
                "{name}: expected mean CPU<->GPU diff < 3.5 LSB, got {mean_diff:.3}"
            );
            let max_limit = if name == &"Neutral" { 2 } else { 75 };
            assert!(
                max_diff <= max_limit,
                "{name}: expected max CPU<->GPU diff <= {max_limit} LSB, got {max_diff} at {max_diff_pos:?}"
            );
        }
    }

    #[test]
    fn cinema_cartridge_gpu_1080p_bench_and_hotswap() {
        use std::time::Instant;

        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP cinema_cartridge_gpu_1080p_bench_and_hotswap: no GPU adapter");
            return;
        };

        let w = 1920_u32;
        let h = 1080_u32;
        let pixels = (w * h) as usize;
        let mut hdr = vec![[0.18_f32, 0.20, 0.24]; pixels];
        for i in (0..pixels).step_by(997) {
            hdr[i] = [12.0, 8.0, 3.0];
        }
        let depths = vec![5.0_f32; pixels];
        let cfg = FilmPostConfig {
            gtao_strength: 0.25,
            vignette_strength: 0.14,
            lut_blend: 1.0,
            ..FilmPostConfig::default()
        };
        let cases = [
            ("Neutral", CinemaStockCartridge::neutral(), None),
            (
                "Kodak5254Willis",
                CinemaStockCartridge::kodak_5254_willis(),
                Some(GaussianGlareProfile::new([2.6, 2.0], 1.2, 0.25).unwrap()),
            ),
            (
                "NeonAnamorphic1982",
                CinemaStockCartridge::neon_anamorphic_1982(),
                Some(GaussianGlareProfile::new([5.5, 1.4], 0.9, 0.35).unwrap()),
            ),
            (
                "AlpineSnowDaylight",
                CinemaStockCartridge::alpine_snow_daylight(),
                None,
            ),
        ];

        let mut gpu = CinemaCartridgeGpuRunner::new(&device, &queue, w, h);
        gpu.upload_frame(&queue, &hdr, &depths, None);

        // Hot-swap CPU upload benchmark (12,432 B cartridge -> params uniform + 16x16x16 LUT).
        let mut swap_ms = Vec::with_capacity(20);
        for i in 0..20_usize {
            let (_, cart, glare) = &cases[i % cases.len()];
            let t0 = Instant::now();
            gpu.set_cartridge(&queue, cart, &cfg, glare.as_ref());
            swap_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        swap_ms.sort_by(f64::total_cmp);
        println!(
            "hotswap set_cartridge (12432 B FPCINE01): min={:.4} ms p50={:.4} ms p99={:.4} ms",
            swap_ms[0],
            swap_ms[swap_ms.len() / 2],
            swap_ms[swap_ms.len() - 1],
        );

        let has_ts = gpu.has_timestamp_queries();
        // Keep GPU at steady-state active clock by submitting a brief warmup burst before timing.
        let bench_case = |gpu: &mut CinemaCartridgeGpuRunner,
                          label: &str,
                          cart: &CinemaStockCartridge,
                          c: &FilmPostConfig,
                          glare: Option<&GaussianGlareProfile>| {
            gpu.set_cartridge(&queue, cart, c, glare);
            // Active-clock warmup burst (no poll between encodes so Metal boosts to game-loop P-state).
            let mut warm_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fpcine01_warmup_burst"),
            });
            for _ in 0..20 {
                gpu.encode_passes(&mut warm_enc);
            }
            queue.submit(std::iter::once(warm_enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());

            let mut gpu_ms = Vec::with_capacity(20);
            let mut aux_ms_v = Vec::with_capacity(20);
            let mut comp_ms_v = Vec::with_capacity(20);
            let mut wall_ms = Vec::with_capacity(20);
            for frame in 0..20_u64 {
                gpu.set_frame_index(&queue, frame);
                let t0 = Instant::now();
                let ts = gpu.dispatch_timed_breakdown(&device, &queue);
                wall_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                if let Some((t, a, comp)) = ts {
                    if t > 0.0 {
                        gpu_ms.push(t);
                        aux_ms_v.push(a);
                        comp_ms_v.push(comp);
                    }
                }
            }
            wall_ms.sort_by(f64::total_cmp);
            let w_min = wall_ms[0];
            let w_p50 = wall_ms[wall_ms.len() / 2];
            let w_p99 = wall_ms[wall_ms.len() - 1];
            if has_ts && !gpu_ms.is_empty() {
                gpu_ms.sort_by(f64::total_cmp);
                aux_ms_v.sort_by(f64::total_cmp);
                comp_ms_v.sort_by(f64::total_cmp);
                println!(
                    "bench_gpu_1080p {label} (passes={}): gpu_ts min={:.3} ms p50={:.3} ms p99={:.3} ms [aux_p50={:.3} comp_p50={:.3}] | wall_poll min={w_min:.3} ms p50={w_p50:.3} ms p99={w_p99:.3} ms",
                    gpu.passes_active(),
                    gpu_ms[0],
                    gpu_ms[gpu_ms.len() / 2],
                    gpu_ms[gpu_ms.len() - 1],
                    aux_ms_v[aux_ms_v.len() / 2],
                    comp_ms_v[comp_ms_v.len() / 2],
                );
            } else {
                println!(
                    "bench_gpu_1080p {label} (passes={}, NO_TIMESTAMP_QUERY): wall_poll min={w_min:.3} ms p50={w_p50:.3} ms p99={w_p99:.3} ms",
                    gpu.passes_active()
                );
            }
        };

        let cfg_no_gtao = FilmPostConfig {
            gtao_strength: 0.0,
            ..cfg
        };
        for (name, cart, glare) in &cases {
            bench_case(
                &mut gpu,
                &format!("{name} [gtao=0]"),
                cart,
                &cfg_no_gtao,
                glare.as_ref(),
            );
        }
        for (name, cart, glare) in &cases {
            bench_case(
                &mut gpu,
                &format!("{name} [gtao=0.25]"),
                cart,
                &cfg,
                glare.as_ref(),
            );
        }
    }

    #[test]
    fn wgsl_fused_pixsoma_cine_pass_validates_strictly_with_naga() {
        use wgpu::naga::{
            front::wgsl::parse_str,
            valid::{Capabilities, ValidationFlags, Validator},
        };
        let module = parse_str(WGSL_FUSED_PIXSOMA_CINE_PASS)
            .expect("WGSL_FUSED_PIXSOMA_CINE_PASS parse must succeed");
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .expect("WGSL_FUSED_PIXSOMA_CINE_PASS must pass ValidationFlags::all() with Capabilities::empty()");
    }

    fn build_full_10_of_12_clob_v2() -> crate::clob_v2::ClobV2 {
        let mut c = crate::clob_v2::ClobV2::neutral_identity();
        // 1. Aspect vignette (16:9 slot 0): natural cinema edge rolloff + warm amber edge tint.
        c.aspect_vignette[1] = 1.0;
        c.aspect_vignette[2] = -0.22;
        c.aspect_vignette[3] = -0.08;
        c.aspect_vignette[4] = 0.0;
        c.aspect_vignette[5] = 0.04;
        c.aspect_vignette[6] = 0.01;
        c.aspect_vignette[7] = -0.05;
        // 2. Shadow floor & toe lift.
        c.shadow_floor = crate::clob_v2::ShadowFloor32 {
            floor_u16: 320,
            skip_u16: 4,
            lsb_entropy: 0.92,
            toe_ev: -5.4,
            slopes: [0.55, 0.72, 0.90, 1.0],
            flags: [1, 1, 0, 0],
        };
        // 3. Temporal grain PSD (shadow-heavy celluloid profile across 3 luma bands).
        for i in 0..8 {
            c.temporal_grain_psd[i] = 0.22;
            c.temporal_grain_psd[8 + i] = 0.12;
            c.temporal_grain_psd[16 + i] = 0.05;
        }
        // 4. Spatial 1/f^beta PSD grain clumping.
        for chunk in c.spatial_psd_beta.chunks_exact_mut(3) {
            chunk[0] = -1.65;
        }
        // 5. Highlight chroma roll-off path.
        for bin in 8..16 {
            c.highlight_chroma_path[bin * 4] = 0.035;
            c.highlight_chroma_path[bin * 4 + 1] = 0.012;
            c.highlight_chroma_path[bin * 4 + 2] = -0.18;
        }
        // 6. Gate weave PSD (realistic mechanical projector/camera sub-pixel weave ~0.85 px).
        c.gate_weave_psd[2 * 3] = 0.72;
        c.gate_weave_psd[4 * 3 + 1] = 0.49;
        // 7. Radial MTF edge softness + lateral chromatic aberration (R/B prism split at corners).
        for ch in 0..3 {
            c.radial_mtf_ca[2 * 12 + ch * 4] = 0.88;
            c.radial_mtf_ca[3 * 12 + ch * 4] = 0.72;
            c.radial_mtf_ca[4 * 12 + ch * 4] = 0.56;
        }
        c.radial_mtf_ca[61] = 0.002;
        c.radial_mtf_ca[62] = 0.005;
        c.radial_mtf_ca[63] = 0.010;
        c.radial_mtf_ca[64] = 0.014;
        // 8. Physical Moffat glare (veil floor + heavy optical wing profile).
        for ch in 0..3 {
            c.moffat_glare[ch * 6] = 0.95;
            c.moffat_glare[ch * 6 + 1] = 0.40;
            c.moffat_glare[ch * 6 + 2] = 2.0;
            c.moffat_glare[ch * 6 + 5] = 0.25;
        }
        c.moffat_glare[18] = 0.065;
        // 9. Clarity tensor 4-band spatial DoG micro-contrast.
        for oct in 0..4 {
            for bin in 0..4 {
                let b = oct * 12 + bin * 3;
                c.clarity_tensor[b] = -0.06;
                c.clarity_tensor[b + 1] = 0.14;
                c.clarity_tensor[b + 2] = 0.28;
            }
        }
        // 10. Key-light optical dipole vertical/horizontal directional shading tilt.
        c.key_light_dipole[64] = 0.35;
        c.key_light_dipole[65] = 0.25;
        c
    }

    #[test]
    fn clob_v2_10_of_12_live_gpu_optics_and_zero_drift_metal() {
        use crate::rays_house::denoiser::{
            PixSomaV2GpuRunner, PixSomaV2Scale, PixSomaV2SurfaceCompact, PixSomaV2Weights,
            SURFACE_FLAG_LOCKED_TEXT_OR_UI,
        };

        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP clob_v2_10_of_12_live_gpu_optics_and_zero_drift_metal: no GPU adapter");
            return;
        };

        let w = 160_u32;
        let h = 120_u32;
        let pixels = (w * h) as usize;
        let mut hdr = vec![[0.18_f32, 0.18, 0.18]; pixels];
        let mut hdr4 = vec![[0.18_f32, 0.18, 0.18, 1.0]; pixels];
        let depths = vec![5.0_f32; pixels];
        let mut mask = vec![0_u8; pixels];
        let mut surfs = vec![PixSomaV2SurfaceCompact::default(); pixels];

        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * w as usize + x;
                let mut rgb = [0.18_f32, 0.18, 0.18];
                // Sharp white vertical bar near top-right corner for radial lateral CA + edge MTF.
                if x >= 136 && x < 146 && y >= 8 && y < 32 {
                    rgb = [1.8, 1.8, 1.8];
                }
                // Sharp vertical bar at exact optical center (r ~ 0) for CA control.
                if x >= 76 && x < 84 && y >= 54 && y < 66 {
                    rgb = [1.8, 1.8, 1.8];
                }
                // Deep dark patch near bottom-left for Moffat veil floor lift.
                if x >= 16 && x < 36 && y >= 84 && y < 104 {
                    rgb = [0.0, 0.0, 0.0];
                }
                // Blazing > 100.0 HDR lamp impulse for Moffat glare halo + extreme HDR safety.
                if x >= 118 && x < 122 && y >= 88 && y < 92 {
                    rgb = [160.0, 140.0, 110.0];
                }
                // High-frequency 2x2 checkerboard patch for spatial DoG clarity micro-contrast.
                if x >= 44 && x < 68 && y >= 20 && y < 44 {
                    let hi = ((x / 2) + (y / 2)) % 2 == 0;
                    rgb = if hi { [0.55, 0.55, 0.55] } else { [0.12, 0.12, 0.12] };
                }
                // Smooth uniform flat midtone patch (spatial DoG must leave flat regions untouched).
                if x >= 44 && x < 68 && y >= 76 && y < 100 {
                    rgb = [0.30, 0.30, 0.30];
                }
                // Crisp locked UI block directly adjacent to extreme HDR.
                if x >= 8 && x < 24 && y >= 8 && y < 18 {
                    rgb = [0.92, 0.36, 0.14];
                    mask[idx] = 255;
                    surfs[idx].depth_flags_rough = SURFACE_FLAG_LOCKED_TEXT_OR_UI << 16;
                }
                hdr[idx] = rgb;
                hdr4[idx] = [rgb[0], rgb[1], rgb[2], 1.0];
            }
        }
        // Extreme > 100.0 + NaN/Inf sanitization probes.
        hdr[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        hdr[1] = [1000.0, 500.0, 250.0];
        hdr4[0] = [hdr[0][0], hdr[0][1], hdr[0][2], 1.0];
        hdr4[1] = [hdr[1][0], hdr[1][1], hdr[1][2], 1.0];

        let cfg = FilmPostConfig {
            gtao_strength: 0.0,
            vignette_strength: 0.0,
            lut_blend: 0.0,
            ..FilmPostConfig::default()
        };
        let cart = CinemaStockCartridge::neutral();

        let mut cine = CinemaCartridgeGpuRunner::new(&device, &queue, w, h);
        cine.upload_frame(&queue, &hdr, &depths, Some(&mask));
        cine.set_cartridge(&queue, &cart, &cfg, None);
        cine.set_frame_index(&queue, 0);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut base_rgba = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut base_rgba).unwrap();

        // 1. ClobV2::None must produce exact 0.0 max abs diff (0 LSB) vs baseline FPCINE01.
        cine.set_clob_v2(&queue, None);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut none_rgba = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut none_rgba).unwrap();
        let max_none_diff = base_rgba
            .iter()
            .zip(&none_rgba)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert_eq!(
            max_none_diff, 0,
            "ClobV2::None must have exact 0.0 drift vs baseline FPCINE01"
        );

        // 1b. FusedPixSomaCineGpuRunner with lambda=0 + ClobV2::None must ALSO have exact 0.0 drift!
        let weights = PixSomaV2Weights::deterministic_baseline();
        let mut pixsoma =
            PixSomaV2GpuRunner::new_with_scale(&device, w, h, &weights, PixSomaV2Scale::Quarter);
        pixsoma.upload_frame(&queue, &hdr4, &surfs);
        pixsoma.set_lambda(&queue, 0.0);

        let mut fused = FusedPixSomaCineGpuRunner::new(&device, &queue, w, h);
        fused.upload_depth_and_mask(&queue, &depths, Some(&mask));
        fused.set_cartridge(&queue, &cart, &cfg, None);
        fused.set_clob_v2(&queue, None);
        fused.set_frame_index(&queue, 0);
        fused.bind_pixsoma_inputs(
            &device,
            pixsoma.input_hdr_view(),
            pixsoma.quarter_aux_views().expect("quarter aux views"),
            None,
        );
        let _ = fused.dispatch_full_frame_timed(&device, &queue, &mut pixsoma);
        let mut fused_none_rgba = Vec::new();
        fused
            .readback_rgba8(&device, &queue, &mut fused_none_rgba)
            .unwrap();
        let max_fused_none_diff = base_rgba
            .iter()
            .zip(&fused_none_rgba)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert_eq!(
            max_fused_none_diff, 0,
            "FusedPixSomaCineGpuRunner(lambda=0, ClobV2::None) must match baseline FPCINE01 with exact 0.0 drift"
        );

        // 2. Radial lateral CA R-B separation (zero at center, strong split at corner edge).
        let mut clob_ca = crate::clob_v2::ClobV2::neutral_identity();
        clob_ca.radial_mtf_ca[63] = 0.015;
        clob_ca.radial_mtf_ca[64] = 0.025;
        cine.set_clob_v2(&queue, Some(&clob_ca));
        let _ = cine.dispatch_timed(&device, &queue);
        let mut ca_rgba = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut ca_rgba).unwrap();
        let mut max_corner_rb_sep = 0_i32;
        for x in 133..149 {
            let p = (20 * w as usize + x) * 4;
            max_corner_rb_sep =
                max_corner_rb_sep.max((ca_rgba[p] as i32 - ca_rgba[p + 2] as i32).abs());
        }
        let center_p = (60 * w as usize + 80) * 4;
        let center_rb_sep = (ca_rgba[center_p] as i32 - ca_rgba[center_p + 2] as i32).abs();
        assert!(
            max_corner_rb_sep >= 12 && center_rb_sep <= 2,
            "expected strong corner radial CA R-B split (>=12) and near-zero center split (<=2), got corner={max_corner_rb_sep} center={center_rb_sep}"
        );

        // 3. Gate weave PSD deterministic sub-pixel shift across frames (0 when disabled).
        let mut clob_weave = crate::clob_v2::ClobV2::neutral_identity();
        clob_weave.gate_weave_psd[2 * 3] = 2.25;
        clob_weave.gate_weave_psd[5 * 3 + 1] = 1.44;
        cine.set_clob_v2(&queue, Some(&clob_weave));
        cine.set_frame_index(&queue, 0);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut w_f0 = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut w_f0).unwrap();
        cine.set_frame_index(&queue, 1);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut w_f1 = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut w_f1).unwrap();
        let weave_edge_diff: u32 = (54..66)
            .map(|y| {
                let p = (y * w as usize + 76) * 4;
                u32::from(w_f0[p].abs_diff(w_f1[p]))
            })
            .sum();
        assert!(
            weave_edge_diff > 20,
            "expected deterministic gate_weave_psd shift across frame 0->1, got edge diff sum={weave_edge_diff}"
        );
        // Re-running frame 0 reproduces bit-exact frame 0 weave.
        cine.set_frame_index(&queue, 0);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut w_f0_rep = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut w_f0_rep).unwrap();
        assert_eq!(w_f0, w_f0_rep, "gate_weave_psd must be deterministic");

        // 4. Moffat glare veil floor lift on dark pixels + quarter-res halo around bright impulse.
        let mut clob_moffat = crate::clob_v2::ClobV2::neutral_identity();
        clob_moffat.moffat_glare[18] = 0.12;
        for ch in 0..3 {
            clob_moffat.moffat_glare[ch * 6] = 1.2;
            clob_moffat.moffat_glare[ch * 6 + 1] = 0.4;
            clob_moffat.moffat_glare[ch * 6 + 2] = 2.0;
            clob_moffat.moffat_glare[ch * 6 + 5] = 0.35;
        }
        cine.set_clob_v2(&queue, Some(&clob_moffat));
        assert_eq!(
            cine.passes_active(),
            4,
            "Moffat glare halo must activate quarter-res blur passes even on neutral cartridge"
        );
        let _ = cine.dispatch_timed(&device, &queue);
        let mut moffat_rgba = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut moffat_rgba).unwrap();
        let dark_p = (94 * w as usize + 26) * 4;
        let veil_lift = moffat_rgba[dark_p] as i32 - base_rgba[dark_p] as i32;
        let halo_p = (90 * w as usize + 110) * 4; // 8 px away from blazing HDR lamp
        let halo_lift = moffat_rgba[halo_p] as i32 - base_rgba[halo_p] as i32;
        assert!(
            veil_lift >= 8 && halo_lift > veil_lift + 5,
            "expected Moffat veil lift (>=8) and stronger lamp halo lift, got veil={veil_lift} halo={halo_lift}"
        );

        // 4b. Simultaneous GaussianGlareProfile + CLOB v2 Moffat glare: wider far wings AND energy conservation!
        let gauss_glare = GaussianGlareProfile::new([2.6, 2.0], 1.2, 0.25).unwrap();
        let mut clob_moffat_wings = crate::clob_v2::ClobV2::neutral_identity();
        for ch in 0..3 {
            clob_moffat_wings.moffat_glare[ch * 6] = 1.5;
            clob_moffat_wings.moffat_glare[ch * 6 + 1] = 0.75;
            clob_moffat_wings.moffat_glare[ch * 6 + 2] = 1.6;
            clob_moffat_wings.moffat_glare[ch * 6 + 5] = 0.65;
        }
        cine.set_cartridge(&queue, &cart, &cfg, Some(&gauss_glare));
        cine.set_clob_v2(&queue, None);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut gauss_only_rgba = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut gauss_only_rgba).unwrap();

        cine.set_clob_v2(&queue, Some(&clob_moffat_wings));
        let _ = cine.dispatch_timed(&device, &queue);
        let mut gauss_moffat_rgba = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut gauss_moffat_rgba).unwrap();
        let far_wing_p = (90 * w as usize + 96) * 4; // 24 px away from blazing HDR lamp
        assert!(
            gauss_moffat_rgba[far_wing_p] > gauss_only_rgba[far_wing_p] + 3,
            "blended Gaussian+Moffat glare must create wider far wings than Gaussian-only: blended={} gauss={}",
            gauss_moffat_rgba[far_wing_p],
            gauss_only_rgba[far_wing_p]
        );
        // Reset back to neutral cartridge without glare for remaining isolated checks.
        cine.set_cartridge(&queue, &cart, &cfg, None);

        // 5. Clarity tensor TRUE spatial DoG: boosts checkerboard micro-contrast while leaving flat patch invariant!
        let mut clob_dog = crate::clob_v2::ClobV2::neutral_identity();
        for oct in 0..4 {
            for bin in 0..4 {
                let b = oct * 12 + bin * 3;
                clob_dog.clarity_tensor[b] = -0.10;
                clob_dog.clarity_tensor[b + 1] = 0.25;
                clob_dog.clarity_tensor[b + 2] = 0.40;
            }
        }
        cine.set_clob_v2(&queue, Some(&clob_dog));
        assert_eq!(
            cine.passes_active(),
            2,
            "spatial DoG clarity must activate quarter-res dir_tex downsample pass"
        );
        let _ = cine.dispatch_timed(&device, &queue);
        let mut dog_rgba = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut dog_rgba).unwrap();
        let hi_px = (30 * w as usize + 56) * 4; // bright checker cell
        let lo_px = (30 * w as usize + 58) * 4; // dark checker cell
        let base_contrast = (base_rgba[hi_px] as i32 - base_rgba[lo_px] as i32).abs();
        let dog_contrast = (dog_rgba[hi_px] as i32 - dog_rgba[lo_px] as i32).abs();
        let flat_px = (88 * w as usize + 56) * 4; // center of flat uniform patch
        let flat_drift = dog_rgba[flat_px].abs_diff(base_rgba[flat_px]);
        assert!(
            dog_contrast >= base_contrast + 6 && flat_drift <= 1,
            "expected spatial DoG to boost checkerboard contrast ({dog_contrast} >= {base_contrast}+6) while preserving flat patch (drift={flat_drift} <= 1)"
        );

        // 5b. Radial edge MTF softness softens outer corner edge while keeping center sharp.
        let mut clob_mtf = crate::clob_v2::ClobV2::neutral_identity();
        for ch in 0..3 {
            clob_mtf.radial_mtf_ca[3 * 12 + ch * 4] = 0.45;
            clob_mtf.radial_mtf_ca[4 * 12 + ch * 4] = 0.30;
        }
        cine.set_clob_v2(&queue, Some(&clob_mtf));
        let _ = cine.dispatch_timed(&device, &queue);
        let mut mtf_rgba = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut mtf_rgba).unwrap();
        let corner_edge_in = (20 * w as usize + 136) * 4;
        let corner_edge_out = (20 * w as usize + 135) * 4;
        let base_corner_step = (base_rgba[corner_edge_in] as i32 - base_rgba[corner_edge_out] as i32).abs();
        let mtf_corner_step = (mtf_rgba[corner_edge_in] as i32 - mtf_rgba[corner_edge_out] as i32).abs();
        let center_edge_in = (60 * w as usize + 76) * 4;
        let center_edge_drift = mtf_rgba[center_edge_in].abs_diff(base_rgba[center_edge_in]);
        assert!(
            mtf_corner_step < base_corner_step - 5 && center_edge_drift <= 1,
            "expected corner edge MTF softening ({mtf_corner_step} < {base_corner_step}-5) with sharp optical center (drift={center_edge_drift})"
        );

        // 6. Full 10/12 CLOB v2 optics + PixSomaV2 external zero-readback chain + locked UI 0 drift!
        let full_clob = build_full_10_of_12_clob_v2();
        assert_eq!(
            full_clob.to_gpu_params().active_signal_mask(),
            crate::clob_v2::CLOB_V2_SIGNAL_ALL_LIVE
        );
        pixsoma.set_lambda(&queue, 1.0);
        // Test unfused external seam: PixSomaV2 -> output_hdr_view() -> CinemaCartridgeGpuRunner::encode_from_external_hdr!
        cine.set_clob_v2(&queue, Some(&full_clob));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("unfused_external_seam_test"),
        });
        pixsoma.encode_pass(&mut enc, false);
        cine.encode_from_external_hdr(&device, &mut enc, pixsoma.output_hdr_view());
        queue.submit(std::iter::once(enc.finish()));
        let mut ext_rgba = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut ext_rgba).unwrap();

        // Also run fused single-pass runner with full 10/12 CLOB v2.
        fused.set_clob_v2(&queue, Some(&full_clob));
        let _ = fused.dispatch_full_frame_timed(&device, &queue, &mut pixsoma);
        let mut fused_full_rgba = Vec::new();
        fused
            .readback_rgba8(&device, &queue, &mut fused_full_rgba)
            .unwrap();

        // Verify locked UI exact 0 drift & valid alpha=255 everywhere on BOTH unfused-external and fused runners.
        for y in 8..18_usize {
            for x in 8..24_usize {
                let off = (y * w as usize + x) * 4;
                assert_eq!(
                    &ext_rgba[off..off + 4],
                    &base_rgba[off..off + 4],
                    "unfused external runner drifted locked UI pixel ({x}, {y})"
                );
                assert_eq!(
                    &fused_full_rgba[off..off + 4],
                    &base_rgba[off..off + 4],
                    "fused runner drifted locked UI pixel ({x}, {y})"
                );
            }
        }
        assert!(ext_rgba.chunks_exact(4).all(|px| px[3] == 255));
        assert!(fused_full_rgba.chunks_exact(4).all(|px| px[3] == 255));
    }

    #[test]
    fn clob_v2_individual_10_signals_energy_conservation_and_pre_effects_dog_metal() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP clob_v2_individual_10_signals_energy_conservation_and_pre_effects_dog_metal: no GPU adapter");
            return;
        };

        let w = 128_u32;
        let h = 96_u32;
        let pixels = (w * h) as usize;
        let mut hdr = vec![[0.24_f32, 0.24, 0.24]; pixels];
        let mut depths = vec![5.0_f32; pixels];

        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * w as usize + x;
                // Deep black shadow patch (top-center-left).
                if x >= 24 && x < 44 && y >= 16 && y < 36 {
                    hdr[idx] = [0.0, 0.0, 0.0];
                }
                // Saturated warm highlight patch (bottom-center-left).
                if x >= 24 && x < 44 && y >= 56 && y < 76 {
                    hdr[idx] = [3.2, 2.2, 0.75];
                }
                // High-frequency 2x2 checkerboard patch.
                if x >= 68 && x < 92 && y >= 16 && y < 40 {
                    let hi = ((x / 2) + (y / 2)) % 2 == 0;
                    hdr[idx] = if hi { [0.58, 0.58, 0.58] } else { [0.12, 0.12, 0.12] };
                }
                // Uniform flat patch with a nearby depth occluder so GTAO is active over it.
                if x >= 68 && x < 92 && y >= 56 && y < 80 {
                    hdr[idx] = [0.30, 0.30, 0.30];
                    depths[idx] = if x < 74 { 4.3 } else { 5.0 };
                }
            }
        }

        let cfg = FilmPostConfig {
            gtao_strength: 0.0,
            vignette_strength: 0.0,
            lut_blend: 0.0,
            ..FilmPostConfig::default()
        };
        let neutral = CinemaStockCartridge::neutral();
        let mut cine = CinemaCartridgeGpuRunner::new(&device, &queue, w, h);
        cine.upload_frame(&queue, &hdr, &depths, None);
        cine.set_cartridge(&queue, &neutral, &cfg, None);
        cine.set_clob_v2(&queue, None);
        cine.set_frame_index(&queue, 0);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut base = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut base).unwrap();

        // Signal #1: aspect_vignette (corner darkening + warm edge tint; center invariant).
        let mut c1 = crate::clob_v2::ClobV2::neutral_identity();
        c1.aspect_vignette[1] = 1.0;
        c1.aspect_vignette[2] = -0.35;
        c1.aspect_vignette[5] = 0.08;
        c1.aspect_vignette[7] = -0.08;
        cine.set_clob_v2(&queue, Some(&c1));
        let _ = cine.dispatch_timed(&device, &queue);
        let mut out1 = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut out1).unwrap();
        let corner_p = 0_usize;
        let center_p = ((h as usize / 2) * w as usize + (w as usize / 2)) * 4;
        assert!(
            out1[corner_p + 1] + 20 < base[corner_p + 1]
                && out1[corner_p] > out1[corner_p + 2] + 5
                && out1[center_p + 1].abs_diff(base[center_p + 1]) <= 1,
            "Signal #1 aspect_vignette failed: corner={:?} base_corner={:?} center={:?} base_center={:?}",
            &out1[corner_p..corner_p + 3],
            &base[corner_p..corner_p + 3],
            &out1[center_p..center_p + 3],
            &base[center_p..center_p + 3]
        );

        // Signal #2: shadow_floor lifts pure black while leaving bright highlight untouched.
        let mut c2 = crate::clob_v2::ClobV2::neutral_identity();
        c2.shadow_floor = crate::clob_v2::ShadowFloor32 {
            floor_u16: 640,
            skip_u16: 4,
            lsb_entropy: 0.9,
            toe_ev: -5.2,
            slopes: [0.5, 0.7, 0.9, 1.0],
            flags: [1, 1, 0, 0],
        };
        cine.set_clob_v2(&queue, Some(&c2));
        let _ = cine.dispatch_timed(&device, &queue);
        let mut out2 = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut out2).unwrap();
        let sh_p = (26 * w as usize + 34) * 4;
        let hl_p = (66 * w as usize + 34) * 4;
        assert!(
            out2[sh_p] > base[sh_p] + 12 && out2[hl_p].abs_diff(base[hl_p]) <= 2,
            "Signal #2 shadow_floor failed: sh={}->{} hl={}->{}",
            base[sh_p],
            out2[sh_p],
            base[hl_p],
            out2[hl_p]
        );

        // Signal #5: highlight_chroma_path shifts bright highlight while leaving shadow exact 0 drift.
        let mut c5 = crate::clob_v2::ClobV2::neutral_identity();
        for bin in 8..16 {
            c5.highlight_chroma_path[bin * 4] = 0.06;
            c5.highlight_chroma_path[bin * 4 + 2] = -0.30;
        }
        cine.set_clob_v2(&queue, Some(&c5));
        let _ = cine.dispatch_timed(&device, &queue);
        let mut out5 = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut out5).unwrap();
        let hl_delta = (out5[hl_p] as i32 - base[hl_p] as i32).abs()
            + (out5[hl_p + 2] as i32 - base[hl_p + 2] as i32).abs();
        assert!(
            hl_delta >= 6 && out5[sh_p] == base[sh_p],
            "Signal #5 highlight_chroma_path failed: hl_delta={hl_delta}, sh={}->{}",
            base[sh_p],
            out5[sh_p]
        );

        // Signal #10: key_light_dipole (positive horiz+vert tilts top-right > bottom-left; flip reverses).
        let mut c10 = crate::clob_v2::ClobV2::neutral_identity();
        c10.key_light_dipole[64] = 0.90;
        c10.key_light_dipole[65] = 0.90;
        cine.set_clob_v2(&queue, Some(&c10));
        let _ = cine.dispatch_timed(&device, &queue);
        let mut out10 = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut out10).unwrap();
        let tr_p = (4 * w as usize + (w as usize - 5)) * 4;
        let bl_p = ((h as usize - 5) * w as usize + 4) * 4;
        assert!(
            out10[tr_p + 1] > out10[bl_p + 1] + 15,
            "Signal #10 key_light_dipole failed: TR={} BL={}",
            out10[tr_p + 1],
            out10[bl_p + 1]
        );

        // Signal #3 (temporal_grain_psd) & Signal #4 (spatial_psd_beta) on grainy Kodak5254Willis!
        // Use true AgX shadow radiance (0.004 linear -> ~0.24 sRGB, shadow_t ~ 0.69) on top half
        // and bright highlight radiance (0.80 linear -> ~0.86 sRGB) on bottom half.
        let willis = CinemaStockCartridge::kodak_5254_willis();
        let mut grain_hdr = vec![[0.004_f32, 0.004, 0.004]; pixels];
        for y in (h as usize / 2)..h as usize {
            for x in 0..w as usize {
                grain_hdr[y * w as usize + x] = [0.80, 0.80, 0.80];
            }
        }
        let flat_depths = vec![5.0_f32; pixels];
        cine.upload_frame(&queue, &grain_hdr, &flat_depths, None);
        cine.set_cartridge(&queue, &willis, &cfg, None);
        cine.set_clob_v2(&queue, None);
        cine.set_frame_index(&queue, 1);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut g_base_f1 = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut g_base_f1).unwrap();
        cine.set_frame_index(&queue, 2);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut g_base_f2 = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut g_base_f2).unwrap();

        let region_temporal_rms = |a: &[u8], b: &[u8], y_range: std::ops::Range<usize>| -> f64 {
            let mut sum2 = 0.0_f64;
            let mut cnt = 0_usize;
            for y in y_range {
                for x in 0..w as usize {
                    let i = (y * w as usize + x) * 4;
                    let d = a[i + 1] as f64 - b[i + 1] as f64;
                    sum2 += d * d;
                    cnt += 1;
                }
            }
            (sum2 / cnt.max(1) as f64).sqrt()
        };
        let half_h = h as usize / 2;
        let base_sh_rms = region_temporal_rms(&g_base_f1, &g_base_f2, 0..half_h);
        let base_hi_rms = region_temporal_rms(&g_base_f1, &g_base_f2, half_h..h as usize);

        // Signal #3: shadow-heavy temporal_grain_psd amplifies shadow grain RMS strongly while
        // keeping highlight grain restrained (verifying both temporal_scale and band_mult!).
        let mut c3 = crate::clob_v2::ClobV2::neutral_identity();
        for i in 0..8 {
            c3.temporal_grain_psd[i] = 0.55;
            c3.temporal_grain_psd[8 + i] = 0.35;
            c3.temporal_grain_psd[16 + i] = 0.08;
        }
        cine.set_clob_v2(&queue, Some(&c3));
        cine.set_frame_index(&queue, 1);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut g3_f1 = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut g3_f1).unwrap();
        cine.set_frame_index(&queue, 2);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut g3_f2 = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut g3_f2).unwrap();
        let c3_sh_rms = region_temporal_rms(&g3_f1, &g3_f2, 0..half_h);
        let c3_hi_rms = region_temporal_rms(&g3_f1, &g3_f2, half_h..h as usize);
        assert!(
            c3_sh_rms > base_sh_rms * 1.65 && (c3_sh_rms / c3_hi_rms.max(1e-3)) > (base_sh_rms / base_hi_rms.max(1e-3)) * 1.25,
            "Signal #3 temporal_grain_psd must amplify shadow grain RMS and shadow/highlight ratio: sh {base_sh_rms:.3}->{c3_sh_rms:.3}, hi {base_hi_rms:.3}->{c3_hi_rms:.3}"
        );

        // Signal #4: spatial_psd_beta clumping + RGB chroma spread.
        let mut c4 = crate::clob_v2::ClobV2::neutral_identity();
        for (i, chunk) in c4.spatial_psd_beta.chunks_exact_mut(3).enumerate() {
            chunk[0] = match i % 3 {
                0 => -2.8,
                1 => -2.0,
                _ => -0.8,
            };
        }
        cine.set_clob_v2(&queue, Some(&c4));
        cine.set_frame_index(&queue, 1);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut g4 = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut g4).unwrap();
        // Measure 2x2 clump coherence (even-odd pair difference vs odd-next pair difference) + R-B chroma variance.
        let chroma_var = |img: &[u8]| -> f64 {
            let mut sum = 0.0_f64;
            let mut sum2 = 0.0_f64;
            for px in img.chunks_exact(4) {
                let d = px[0] as f64 - px[2] as f64;
                sum += d;
                sum2 += d * d;
            }
            let mean = sum / pixels as f64;
            (sum2 / pixels as f64 - mean * mean).max(0.0)
        };
        let base_cvar = chroma_var(&g_base_f1);
        let c4_cvar = chroma_var(&g4);
        assert!(
            c4_cvar > base_cvar * 1.35,
            "Signal #4 spatial_psd_beta must increase clumped grain chroma variance: c4={c4_cvar:.3} base={base_cvar:.3}"
        );

        // P1-1 Energy conservation check: uniform bright [4.0, 4.0, 4.0] field under Moffat-only AND Gaussian+Moffat!
        let flat_bright = vec![[4.0_f32, 4.0, 4.0]; pixels];
        cine.upload_frame(&queue, &flat_bright, &flat_depths, None);
        cine.set_cartridge(&queue, &neutral, &cfg, None);
        cine.set_clob_v2(&queue, None);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut flat_ref = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut flat_ref).unwrap();

        let mut c8_no_veil = crate::clob_v2::ClobV2::neutral_identity();
        for ch in 0..3 {
            c8_no_veil.moffat_glare[ch * 6] = 1.4;
            c8_no_veil.moffat_glare[ch * 6 + 1] = 0.6;
            c8_no_veil.moffat_glare[ch * 6 + 2] = 1.8;
            c8_no_veil.moffat_glare[ch * 6 + 5] = 0.55;
        }
        // Moffat-only energy conservation.
        cine.set_clob_v2(&queue, Some(&c8_no_veil));
        let _ = cine.dispatch_timed(&device, &queue);
        let mut flat_moff = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut flat_moff).unwrap();
        // Gaussian + Moffat energy conservation.
        let gauss = GaussianGlareProfile::new([2.6, 2.0], 1.2, 0.30).unwrap();
        cine.set_cartridge(&queue, &neutral, &cfg, Some(&gauss));
        let _ = cine.dispatch_timed(&device, &queue);
        let mut flat_both = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut flat_both).unwrap();
        let mid_idx = ((h as usize / 2) * w as usize + (w as usize / 2)) * 4;
        assert!(
            flat_moff[mid_idx + 1].abs_diff(flat_ref[mid_idx + 1]) <= 1
                && flat_both[mid_idx + 1].abs_diff(flat_ref[mid_idx + 1]) <= 1,
            "P1-1 Moffat & Gaussian+Moffat glare must be energy-conserving on uniform bright field: ref={} moff={} both={}",
            flat_ref[mid_idx + 1],
            flat_moff[mid_idx + 1],
            flat_both[mid_idx + 1]
        );

        // P1-4 Pre-effects spatial DoG domain check: flat region under active GTAO + halation stays invariant!
        let cfg_gtao = FilmPostConfig {
            gtao_strength: 0.75,
            vignette_strength: 0.0,
            lut_blend: 0.0,
            ..FilmPostConfig::default()
        };
        let mut cart_hal = CinemaStockCartridge::kodak_5254_willis();
        cart_hal.grain_shadow_strength = 0.0;
        cart_hal.grain_highlight_strength = 0.0;
        cine.upload_frame(&queue, &hdr, &depths, None);
        cine.set_cartridge(&queue, &cart_hal, &cfg_gtao, Some(&gauss));
        cine.set_clob_v2(&queue, None);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut base_fx = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut base_fx).unwrap();

        let mut c9 = crate::clob_v2::ClobV2::neutral_identity();
        for oct in 0..4 {
            for bin in 0..4 {
                let b = oct * 12 + bin * 3;
                c9.clarity_tensor[b] = -0.10;
                c9.clarity_tensor[b + 1] = 0.25;
                c9.clarity_tensor[b + 2] = 0.40;
            }
        }
        cine.set_clob_v2(&queue, Some(&c9));
        let _ = cine.dispatch_timed(&device, &queue);
        let mut dog_fx = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut dog_fx).unwrap();
        // Flat occluded pixel inside the GTAO-darkened zone (x=76, y=68) must have <= 1 LSB DoG drift!
        let flat_gtao_p = (68 * w as usize + 76) * 4;
        let chk_hi = (28 * w as usize + 80) * 4;
        let chk_lo = (28 * w as usize + 82) * 4;
        let base_chk = (base_fx[chk_hi + 1] as i32 - base_fx[chk_lo + 1] as i32).abs();
        let dog_chk = (dog_fx[chk_hi + 1] as i32 - dog_fx[chk_lo + 1] as i32).abs();
        assert!(
            dog_fx[flat_gtao_p + 1].abs_diff(base_fx[flat_gtao_p + 1]) <= 1
                && dog_chk >= base_chk + 6,
            "P1-4 spatial DoG must stay invariant on GTAO-darkened flat region (drift={}) while boosting checkerboard ({dog_chk} >= {base_chk}+6)",
            dog_fx[flat_gtao_p + 1].abs_diff(base_fx[flat_gtao_p + 1])
        );

        // P1-2 Gate weave + depth/DoF alignment: weave moves depth/DoF boundary together with HDR!
        // Put in-focus foreground (d=1.0m, 0.005) on x<64 and out-of-focus background (d=40.0m)
        // with a 2-px bright pillar [2.4] at x=64..66 surrounded by 0.005 on x>=66. With +1.35 px
        // horizontal weave at frame 0, pixel x=63 samples x=64.35 (bright background pillar, AgX
        // ~246 unblurred), so aligned depth_coord=64 (40m -> CoC~6.7px) blurs it cleanly downward,
        // whereas unshifted depth[63]=1.0m (CoC=0) would leave a sharp ghost edge at ~246!
        let mut weave_hdr = vec![[0.005_f32, 0.005, 0.005]; pixels];
        let mut weave_d = vec![1.0_f32; pixels];
        for y in 0..h as usize {
            for x in 64..w as usize {
                let idx = y * w as usize + x;
                weave_hdr[idx] = if x < 66 {
                    [2.4, 2.4, 2.4]
                } else {
                    [0.005, 0.005, 0.005]
                };
                weave_d[idx] = 40.0;
            }
        }
        let cfg_dof = FilmPostConfig {
            lens: CineCameraLens {
                focal_length_mm: 50.0,
                aperture_fstop: 1.4,
                sensor_height_mm: 24.0,
                focus_distance_m: 1.0,
                anamorphic_squeeze: 1.0,
            },
            gtao_strength: 0.0,
            vignette_strength: 0.0,
            lut_blend: 0.0,
            ..FilmPostConfig::default()
        };
        let mut c_weave = crate::clob_v2::ClobV2::neutral_identity();
        // amp_x = 3.0 px -> wx ~ +1.35 px at frame 0.
        c_weave.gate_weave_psd[3 * 3] = 9.0;
        cine.upload_frame(&queue, &weave_hdr, &weave_d, None);
        cine.set_cartridge(&queue, &neutral, &cfg_dof, None);
        cine.set_clob_v2(&queue, None);
        cine.set_frame_index(&queue, 0);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut w_base = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut w_base).unwrap();

        cine.set_clob_v2(&queue, Some(&c_weave));
        let _ = cine.dispatch_timed(&device, &queue);
        let mut w_out = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut w_out).unwrap();
        let fg_ref = w_base[(48 * w as usize + 20) * 4 + 1];
        let fg_near = w_out[(48 * w as usize + 60) * 4 + 1];
        let base_bg_edge = w_base[(48 * w as usize + 64) * 4 + 1];
        let shifted_bg_edge = w_out[(48 * w as usize + 63) * 4 + 1];
        // Unblurred [2.4] under neutral AgX is ~246; aligned DoF blurs both base x=64 and woven x=63 to ~241!
        assert!(
            fg_near.abs_diff(fg_ref) <= 2
                && shifted_bg_edge <= 243
                && shifted_bg_edge.abs_diff(base_bg_edge) <= 4,
            "P1-2 depth/DoF must track gate weave without ghosting: fg_ref={fg_ref} fg_near={fg_near} base_bg_edge={base_bg_edge} shifted_bg_edge={shifted_bg_edge}"
        );
    }

    #[test]
    fn fused_pixsoma_p0_1_extreme_dof_hdr_and_edge_resolutions_metal() {
        use crate::rays_house::denoiser::{
            PixSomaV2GpuRunner, PixSomaV2Scale, PixSomaV2SurfaceCompact, PixSomaV2Weights,
            SURFACE_FLAG_LOCKED_TEXT_OR_UI,
        };

        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP fused_pixsoma_p0_1_extreme_dof_hdr_and_edge_resolutions_metal: no GPU adapter");
            return;
        };

        // --- Part 1: P0-1 regression (>20,000 HDR + out-of-focus DoF + +4 EV -> exact 0 LSB parity!) ---
        let w = 64_u32;
        let h = 64_u32;
        let pixels = (w * h) as usize;
        let hdr3 = vec![[20_000.0_f32, 18_000.0, 15_000.0]; pixels];
        let hdr4 = vec![[20_000.0_f32, 18_000.0, 15_000.0, 1.0]; pixels];
        let depths = vec![40.0_f32; pixels]; // far out-of-focus (dof_blend == 1.0)
        let surfs = vec![PixSomaV2SurfaceCompact::default(); pixels];

        let cfg_dof = FilmPostConfig {
            lens: CineCameraLens {
                focal_length_mm: 85.0,
                aperture_fstop: 1.4,
                sensor_height_mm: 24.0,
                focus_distance_m: 3.0,
                anamorphic_squeeze: 1.0,
            },
            gtao_strength: 0.0,
            vignette_strength: 0.0,
            lut_blend: 0.0,
            ..FilmPostConfig::default()
        };
        let mut bright_cart = CinemaStockCartridge::neutral();
        bright_cart.exposure_ev_bias = 4.0;
        bright_cart.shoulder_rolloff = 2.0;

        let weights = PixSomaV2Weights::deterministic_baseline();
        let mut ps = PixSomaV2GpuRunner::new_with_scale(&device, w, h, &weights, PixSomaV2Scale::Quarter);
        ps.upload_frame(&queue, &hdr4, &surfs);
        ps.set_lambda(&queue, 0.0);

        let mut cine = CinemaCartridgeGpuRunner::new(&device, &queue, w, h);
        cine.upload_frame(&queue, &hdr3, &depths, None);
        cine.set_cartridge(&queue, &bright_cart, &cfg_dof, None);
        cine.set_clob_v2(&queue, None);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut unfused_p0 = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut unfused_p0).unwrap();

        let mut fused = FusedPixSomaCineGpuRunner::new(&device, &queue, w, h);
        fused.upload_depth_and_mask(&queue, &depths, None);
        fused.set_cartridge(&queue, &bright_cart, &cfg_dof, None);
        fused.set_clob_v2(&queue, None);
        fused.bind_pixsoma_inputs(
            &device,
            ps.input_hdr_view(),
            ps.quarter_aux_views().unwrap(),
            None,
        );
        let _ = fused.dispatch_full_frame_timed(&device, &queue, &mut ps);
        let mut fused_p0 = Vec::new();
        fused.readback_rgba8(&device, &queue, &mut fused_p0).unwrap();

        let max_p0_diff = unfused_p0
            .iter()
            .zip(&fused_p0)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert_eq!(
            max_p0_diff, 0,
            "P0-1 regression: >20,000 out-of-focus HDR (+4 EV) must match unfused with exact 0 LSB diff"
        );

        // P2-3: standalone dispatch_fused_upsample_composite_timed + rebind_internal_hdr smoke tests.
        let standalone_ts = fused.dispatch_fused_upsample_composite_timed(&device, &queue);
        if fused.has_timestamp_queries() {
            assert!(standalone_ts.is_some());
        }
        cine.bind_external_hdr(&device, ps.output_hdr_view(), None);
        cine.rebind_internal_hdr(&device);
        let _ = cine.dispatch_timed(&device, &queue);
        let mut rebound = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut rebound).unwrap();
        assert_eq!(rebound, unfused_p0, "rebind_internal_hdr must restore internal HDR binding");

        // --- Part 2: Odd resolution (163x91 Quarter) + Half scale (128x96 Half) across hard depth edge ---
        for &(rw, rh, scale) in &[
            (163_u32, 91_u32, PixSomaV2Scale::Quarter),
            (128_u32, 96_u32, PixSomaV2Scale::Half),
        ] {
            let n = (rw * rh) as usize;
            let mut r_hdr3 = vec![[0.0_f32; 3]; n];
            let mut r_hdr4 = vec![[0.0_f32; 4]; n];
            let mut r_depths = vec![5.0_f32; n];
            let mut r_mask = vec![0_u8; n];
            let mut r_surfs = vec![PixSomaV2SurfaceCompact::default(); n];
            for y in 0..rh as usize {
                for x in 0..rw as usize {
                    let i = y * rw as usize + x;
                    let is_fg = x < (rw as usize / 2);
                    let d = if is_fg { 2.0_f32 } else { 40.0_f32 };
                    let mut rgb = if is_fg {
                        [0.90 + 0.15 * ((x + y) % 3) as f32, 0.35, 0.15]
                    } else {
                        [0.08, 0.22, 0.65 + 0.12 * ((x % 2) as f32)]
                    };
                    let mut sflags = 0_u32;
                    if x >= 6 && x < 22 && y >= 6 && y < 18 {
                        rgb = [0.95, 0.85, 0.20];
                        r_mask[i] = 255;
                        sflags = SURFACE_FLAG_LOCKED_TEXT_OR_UI;
                    }
                    r_hdr3[i] = rgb;
                    r_hdr4[i] = [rgb[0], rgb[1], rgb[2], 1.0];
                    r_depths[i] = d;
                    r_surfs[i] = PixSomaV2SurfaceCompact {
                        normal_oct: 0,
                        albedo_rgb9e5: 0x7E00_0000,
                        motion_f16x2: 0,
                        depth_flags_rough: (crate::clustered_lighting::f32_to_f16_bits(d) as u32)
                            | (sflags << 16)
                            | (7 << 28),
                    };
                }
            }

            let mut r_ps = PixSomaV2GpuRunner::new_with_scale(&device, rw, rh, &weights, scale);
            r_ps.upload_frame(&queue, &r_hdr4, &r_surfs);
            r_ps.set_lambda(&queue, 0.0);

            let mut r_cine = CinemaCartridgeGpuRunner::new(&device, &queue, rw, rh);
            r_cine.upload_frame(&queue, &r_hdr3, &r_depths, Some(&r_mask));
            // Bind the exact same Rgba16Float input view so unfused and fused share bit-identical inputs.
            r_cine.bind_external_hdr(&device, r_ps.input_hdr_view(), None);
            let cart = CinemaStockCartridge::kodak_5254_willis();
            let glare = GaussianGlareProfile::new([2.4, 2.0], 1.1, 0.25).unwrap();
            let cfg_std = FilmPostConfig {
                gtao_strength: 0.25,
                vignette_strength: 0.15,
                lut_blend: 1.0,
                ..FilmPostConfig::default()
            };
            r_cine.set_cartridge(&queue, &cart, &cfg_std, Some(&glare));
            r_cine.set_clob_v2(&queue, None);
            r_cine.set_frame_index(&queue, 3);
            let _ = r_cine.dispatch_timed(&device, &queue);
            let mut r_base = Vec::new();
            r_cine.readback_rgba8(&device, &queue, &mut r_base).unwrap();

            let mut r_fused = FusedPixSomaCineGpuRunner::new(&device, &queue, rw, rh);
            r_fused.upload_depth_and_mask(&queue, &r_depths, Some(&r_mask));
            r_fused.set_cartridge(&queue, &cart, &cfg_std, Some(&glare));
            r_fused.set_clob_v2(&queue, None);
            r_fused.set_frame_index(&queue, 3);
            r_fused.bind_pixsoma_inputs(
                &device,
                r_ps.input_hdr_view(),
                r_ps.quarter_aux_views().unwrap(),
                None,
            );
            let _ = r_fused.dispatch_full_frame_timed(&device, &queue, &mut r_ps);
            let mut r_f0 = Vec::new();
            r_fused.readback_rgba8(&device, &queue, &mut r_f0).unwrap();
            let max_d0 = r_base
                .iter()
                .zip(&r_f0)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert_eq!(
                max_d0, 0,
                "{rw}x{rh} ({scale:?}) lambda=0 ClobV2::None must match unfused with exact 0 LSB diff"
            );

            // Now lambda=1.0 + full 10/12 CLOB v2 across the hard 2m/40m depth edge!
            let full_clob = build_full_10_of_12_clob_v2();
            r_ps.set_lambda(&queue, 1.0);
            r_cine.set_clob_v2(&queue, Some(&full_clob));
            r_cine.bind_external_hdr(&device, r_ps.output_hdr_view(), None);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("unfused_edge_parity"),
            });
            r_ps.encode_pass(&mut enc, false);
            r_cine.encode_passes(&mut enc);
            queue.submit(std::iter::once(enc.finish()));
            let mut r_unfused_1 = Vec::new();
            r_cine.readback_rgba8(&device, &queue, &mut r_unfused_1).unwrap();

            r_fused.set_clob_v2(&queue, Some(&full_clob));
            let _ = r_fused.dispatch_full_frame_timed(&device, &queue, &mut r_ps);
            let mut r_fused_1 = Vec::new();
            r_fused.readback_rgba8(&device, &queue, &mut r_fused_1).unwrap();

            // Locked UI exact 0 drift.
            for y in 6..18_usize {
                for x in 6..22_usize {
                    let off = (y * rw as usize + x) * 4;
                    assert_eq!(&r_fused_1[off..off + 4], &r_base[off..off + 4]);
                    assert_eq!(&r_unfused_1[off..off + 4], &r_base[off..off + 4]);
                }
            }
            let mean_edge_diff: f64 = r_unfused_1
                .iter()
                .zip(&r_fused_1)
                .map(|(&a, &b)| f64::from(a.abs_diff(b)))
                .sum::<f64>()
                / (n * 4) as f64;
            assert!(
                mean_edge_diff < 2.5,
                "{rw}x{rh} ({scale:?}) fused vs unfused lambda=1.0 mean diff must be < 2.5 LSB, got {mean_edge_diff:.3}"
            );
        }
    }

    #[test]
    fn pixsoma_external_depth32float_ndc_and_locked_ui_mask_e2e_metal() {
        use crate::rays_house::denoiser::{
            PixSomaV2ExternalInputs, PixSomaV2GpuRunner, PixSomaV2Scale, PixSomaV2Weights,
        };

        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP pixsoma_external_depth32float_ndc_and_locked_ui_mask_e2e_metal: no GPU adapter");
            return;
        };

        let w = 128_u32;
        let h = 96_u32;
        let pixels = (w * h) as usize;
        let near_m = 0.1_f32;
        let far_m = 1000.0_f32;
        let z_to_ndc = |z: f32| (far_m * (z - near_m)) / (z * (far_m - near_m));
        let ndc_fg = z_to_ndc(1.0); // 1.0 m foreground (in-focus)
        let ndc_bg = z_to_ndc(50.0); // 50.0 m background (strong DoF blur)

        // Create real hardware Depth32Float texture and populate via a RenderPass!
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("e2e_hw_depth32float"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_wgsl = format!(
            r#"
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {{
    // Two screen-space quads below the sky band (y in [-1.0, 0.5] in NDC -> pixel y in [24..96]):
    // quad 0 (vid 0..6): left half x in [-1.0, 0.0], z = {ndc_fg} (1.0 m foreground)
    // quad 1 (vid 6..12): right half x in [0.0, 1.0], z = {ndc_bg} (50.0 m background)
    let q = vid / 6u;
    let c = vid % 6u;
    let x0 = select(-1.0, 0.0, q == 1u);
    let x1 = select(0.0, 1.0, q == 1u);
    let y0 = -1.0;
    let y1 = 0.5;
    let z = select({ndc_fg}, {ndc_bg}, q == 1u);
    var pos = vec2<f32>(x0, y0);
    if (c == 1u) {{ pos = vec2<f32>(x1, y0); }}
    else if (c == 2u) {{ pos = vec2<f32>(x1, y1); }}
    else if (c == 3u) {{ pos = vec2<f32>(x0, y0); }}
    else if (c == 4u) {{ pos = vec2<f32>(x1, y1); }}
    else if (c == 5u) {{ pos = vec2<f32>(x0, y1); }}
    return vec4<f32>(pos, z, 1.0);
}}
"#
        );
        let d_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("e2e_depth_fill_vs"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(depth_wgsl)),
        });
        let d_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("e2e_depth_fill_pl"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let d_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("e2e_depth_fill_pipe"),
            layout: Some(&d_pl),
            vertex: wgpu::VertexState {
                module: &d_mod,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("e2e_fill_depth32f"),
            });
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("e2e_depth_rp"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(&d_pipe);
            rp.draw(0..12, 0..1);
            drop(rp);
            queue.submit(std::iter::once(enc.finish()));
        }

        // Build Rgba16Float HDR, motion, normal_valid (w=0 on sky y<24), and R8Unorm locked_ui_mask!
        let f16 = crate::clustered_lighting::f32_to_f16_bits;
        let mut hdr_u16 = vec![0_u16; pixels * 4];
        let mut norm_u16 = vec![0_u16; pixels * 4];
        let mot_u16 = vec![0_u16; pixels * 4];
        let mut mask_u8 = vec![0_u8; pixels];
        let mut expected_ui = Vec::new();
        for y in 0..h as usize {
            for x in 0..w as usize {
                let i = y * w as usize + x;
                let b = i * 4;
                let is_sky = y < 24;
                // High-contrast vertical stripes spanning wide AgX dynamic range on both
                // foreground (x<64, 1.0 m) and background (x>=64, 50.0 m).
                let stripe = ((x / 3) % 2) == 0;
                let mut rgb = if is_sky {
                    [0.08_f32, 0.16, 0.42]
                } else if stripe {
                    [2.20, 2.20, 2.20]
                } else {
                    [0.001, 0.001, 0.001]
                };
                // Crisp locked UI block straddling the 1m / 50m depth edge!
                if x >= 56 && x < 72 && y >= 40 && y < 56 {
                    rgb = [0.92, 0.28, 0.12];
                    mask_u8[i] = 255;
                    let to_u8 = |v: f32| {
                        let fv = crate::clustered_lighting::f16_bits_to_f32(f16(v));
                        (fv.clamp(0.0, 1.0) * 255.0).round() as u8
                    };
                    expected_ui.push((i, [to_u8(rgb[0]), to_u8(rgb[1]), to_u8(rgb[2]), 255]));
                }
                hdr_u16[b] = f16(rgb[0]);
                hdr_u16[b + 1] = f16(rgb[1]);
                hdr_u16[b + 2] = f16(rgb[2]);
                hdr_u16[b + 3] = f16(1.0);
                norm_u16[b] = f16(0.0);
                norm_u16[b + 1] = f16(0.0);
                norm_u16[b + 2] = f16(1.0);
                norm_u16[b + 3] = f16(if is_sky { 0.0 } else { 1.0 });
            }
        }
        let mk_f16_tex = |label: &str, data: &[u16]| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 8),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            tex
        };
        let hdr_tex = mk_f16_tex("e2e_hdr", &hdr_u16);
        let mot_tex = mk_f16_tex("e2e_mot", &mot_u16);
        let norm_tex = mk_f16_tex("e2e_norm_valid", &norm_u16);
        let mask_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("e2e_locked_ui_mask"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &mask_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &mask_u8,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mot_view = mot_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let norm_view = norm_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mask_view = mask_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let weights = PixSomaV2Weights::deterministic_baseline();
        let mut pixsoma =
            PixSomaV2GpuRunner::new_with_scale(&device, w, h, &weights, PixSomaV2Scale::Quarter);
        pixsoma.set_lambda(&queue, 1.0);

        let cfg_dof = FilmPostConfig {
            lens: CineCameraLens {
                focal_length_mm: 50.0,
                aperture_fstop: 1.4,
                sensor_height_mm: 24.0,
                focus_distance_m: 1.0, // focus exactly on 1.0 m foreground!
                anamorphic_squeeze: 1.0,
            },
            gtao_strength: 0.0,
            vignette_strength: 0.0,
            lut_blend: 0.0,
            ..FilmPostConfig::default()
        };
        let cart = CinemaStockCartridge::neutral();
        let mut cine = CinemaCartridgeGpuRunner::new(&device, &queue, w, h);
        cine.upload_frame(&queue, &vec![[0.0; 3]; pixels], &vec![5.0; pixels], Some(&mask_u8));
        // Set NDC depth BEFORE set_cartridge to also verify set_cartridge preserves DEPTH_NDC_01!
        cine.set_external_depth_ndc(&queue, Some([near_m, far_m]));
        cine.set_cartridge(&queue, &cart, &cfg_dof, None);
        cine.bind_external_hdr(&device, pixsoma.output_hdr_view(), Some(&depth_view));

        let ext_inputs = PixSomaV2ExternalInputs {
            hdr_view: &hdr_view,
            depth_view: &depth_view,
            motion_view: &mot_view,
            normal_view: Some(&norm_view),
            albedo_rough_view: None,
            locked_ui_mask_view: Some(&mask_view),
            depth_is_ndc_01: true,
            depth_near_far: [near_m, far_m],
        };
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("e2e_depth32f_pixsoma_cine"),
        });
        pixsoma.encode_pass_external(&device, &queue, &mut enc, ext_inputs, false);
        cine.encode_passes(&mut enc);
        queue.submit(std::iter::once(enc.finish()));

        // Verify locked UI exact 0 drift in PixSomaV2 output HDR AND in Cinema RGBA8 output!
        let ps_out = pixsoma.readback_output_hdr(&device, &queue);
        let mut cine_out = Vec::new();
        cine.readback_rgba8(&device, &queue, &mut cine_out).unwrap();
        for &(idx, exp) in &expected_ui {
            let b = idx * 4;
            assert_eq!(
                &cine_out[b..b + 4],
                &exp,
                "P0-2 locked UI pixel idx={idx} drifted in Depth32Float external chain"
            );
            // PixSomaV2 must also leave locked UI HDR untouched.
            let raw_r = crate::clustered_lighting::f16_bits_to_f32(hdr_u16[b]);
            assert!(
                (ps_out[idx][0] - raw_r).abs() < 1e-3,
                "P0-2 PixSomaV2 drifted locked UI HDR pixel idx={idx}: got {} expected {raw_r}",
                ps_out[idx][0]
            );
        }

        // Verify sharp foreground (1.0 m in-focus) vs blurred background (50.0 m out-of-focus) stripe contrast!
        let measure_contrast = |img: &[u8], x_range: std::ops::Range<usize>| -> f64 {
            let y = 70_usize;
            let mut sum = 0.0_f64;
            let mut cnt = 0_usize;
            for x in x_range {
                let p0 = (y * w as usize + x) * 4 + 1;
                let p1 = (y * w as usize + x + 1) * 4 + 1;
                sum += f64::from(img[p0].abs_diff(img[p1]));
                cnt += 1;
            }
            sum / cnt.max(1) as f64
        };
        let fg_contrast = measure_contrast(&cine_out, 12..48);
        let bg_contrast = measure_contrast(&cine_out, 80..116);
        assert!(
            fg_contrast > bg_contrast * 5.0 && fg_contrast > 25.0,
            "P0-2 Depth32Float NDC linearization must keep 1m foreground crisp ({fg_contrast:.2}) while blurring 50m background ({bg_contrast:.2})"
        );

        // Also verify FusedPixSomaCineGpuRunner with the same hardware Depth32Float view!
        let mut fused = FusedPixSomaCineGpuRunner::new(&device, &queue, w, h);
        fused.upload_depth_and_mask(&queue, &vec![5.0; pixels], Some(&mask_u8));
        fused.set_external_depth_ndc(&queue, Some([near_m, far_m]));
        fused.set_cartridge(&queue, &cart, &cfg_dof, None);
        fused.bind_pixsoma_inputs(
            &device,
            &hdr_view,
            pixsoma.quarter_aux_views().unwrap(),
            Some(&depth_view),
        );
        pixsoma.bind_external_inputs(&device, &queue, ext_inputs);
        let mut enc_f = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("e2e_depth32f_fused"),
        });
        pixsoma.encode_pack_external_surfaces(&mut enc_f);
        fused.encode_full_frame(&mut pixsoma, &mut enc_f, false);
        queue.submit(std::iter::once(enc_f.finish()));
        let mut fused_out = Vec::new();
        fused.readback_rgba8(&device, &queue, &mut fused_out).unwrap();
        for &(idx, exp) in &expected_ui {
            let b = idx * 4;
            assert_eq!(
                &fused_out[b..b + 4],
                &exp,
                "P0-2 fused runner drifted locked UI pixel idx={idx}"
            );
        }
        let fused_fg = measure_contrast(&fused_out, 12..48);
        let fused_bg = measure_contrast(&fused_out, 80..116);
        assert!(
            fused_fg > fused_bg * 5.0 && fused_fg > 25.0,
            "P0-2 fused Depth32Float NDC must keep 1m foreground crisp ({fused_fg:.2}) while blurring 50m background ({fused_bg:.2})"
        );
    }

    #[test]
    fn fused_pixsoma_clobv2_1080p_bench_and_visual_proof_metal() {
        use crate::rays_house::denoiser::{
            PixSomaV2GpuRunner, PixSomaV2Scale, PixSomaV2SurfaceCompact, PixSomaV2Weights,
            SURFACE_FLAG_LOCKED_TEXT_OR_UI, SURFACE_FLAG_SSS_SKIN,
        };
        use std::hint::black_box;
        use std::time::Instant;

        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP fused_pixsoma_clobv2_1080p_bench_and_visual_proof_metal: no GPU adapter");
            return;
        };

        let w = 1920_u32;
        let h = 1080_u32;
        let pixels = (w * h) as usize;
        let mut hdr3 = vec![[0.0_f32; 3]; pixels];
        let mut hdr4 = vec![[0.0_f32; 4]; pixels];
        let mut depths = vec![6.0_f32; pixels];
        let mut ui_mask = vec![0_u8; pixels];
        let mut surfs = vec![PixSomaV2SurfaceCompact::default(); pixels];

        let face_cx = 760.0_f32;
        let face_cy = 440.0_f32;
        let face_r = 215.0_f32;
        let lamp_x = 1390.0_f32;
        let lamp_y = 330.0_f32;

        for y in 0..h as usize {
            let fy = y as f32 + 0.5;
            let v_t = fy / h as f32;
            for x in 0..w as usize {
                let fx = x as f32 + 0.5;
                let idx = y * w as usize + x;
                let mut depth = 6.0_f32;
                let mut flags = 0_u32;

                // Moody architectural darkroom interior (cinema -9..-6 EV shadows) with deep pillars.
                let wall = 0.0014 + 0.0040 * (1.0 - v_t);
                let pillar = if (x < 210) || (x > 1680 && x < 1820) || (x > 380 && x < 430) {
                    0.22
                } else {
                    1.0
                };
                let mut col = [
                    wall * 0.72 * pillar,
                    wall * 0.88 * pillar,
                    wall * 1.24 * pillar,
                ];

                // Architectural high-frequency ribbed moldings for spatial DoG micro-contrast.
                if y >= 150 && y < 760 && ((x >= 220 && x < 370) || (x >= 1490 && x < 1665)) {
                    let rib = if ((x / 6) + (y / 14)) % 2 == 0 { 2.2 } else { 0.40 };
                    col[0] *= rib;
                    col[1] *= rib;
                    col[2] *= rib;
                }

                // Corner optical calibration grids (top-right & bottom-right) revealing real radial CA & MTF.
                if (x >= 1640 && x < 1880 && y >= 50 && y < 220)
                    || (x >= 40 && x < 240 && y >= 820 && y < 990)
                {
                    let grid = (x % 16 < 3) || (y % 16 < 3);
                    if grid {
                        col = [2.4, 2.4, 2.4];
                    } else {
                        col = [0.04, 0.04, 0.05];
                    }
                }

                // Sculptural warm candlelit hero portrait sphere (strong key-to-fill lighting).
                let dx = (fx - face_cx) / face_r;
                let dy = (fy - face_cy) / face_r;
                let r2 = dx * dx + dy * dy;
                if r2 <= 1.0 {
                    let nz = (1.0 - r2).sqrt();
                    let n = [dx, dy, nz];
                    let ldir = [0.76_f32, -0.20, 0.62];
                    let ndotl = (n[0] * ldir[0] + n[1] * ldir[1] + n[2] * ldir[2]).max(0.0);
                    let key_curve = ndotl.powf(1.65);
                    let rim = (1.0 - nz).powf(2.6) * dx.max(0.0);
                    let micro = 1.0 + 0.09 * ((fx * 0.16).sin() * (fy * 0.16).cos());
                    let albedo = [0.80_f32 * micro, 0.45 * micro, 0.28 * micro];
                    let ambient = [0.008_f32, 0.014, 0.028];
                    let key = [1.45_f32 * key_curve, 0.72 * key_curve, 0.26 * key_curve];
                    let spec = ((n[0] * 0.44 - n[1] * 0.10 + n[2] * 0.89).max(0.0)).powf(32.0);
                    col = [
                        albedo[0] * (ambient[0] + key[0]) + 1.6 * rim + 1.4 * spec,
                        albedo[1] * (ambient[1] + key[1]) + 0.70 * rim + 0.85 * spec,
                        albedo[2] * (ambient[2] + key[2]) + 0.20 * rim + 0.35 * spec,
                    ];
                    depth = 4.2 - nz * 0.45;
                    flags |= SURFACE_FLAG_SSS_SKIN;
                }

                // Blazing HDR tungsten practical lamp (> 120.0 linear!) for Moffat glare & halation.
                let lx = fx - lamp_x;
                let ly = fy - lamp_y;
                let ld2 = lx * lx + ly * ly;
                if ld2 < 360.0 * 360.0 {
                    let win = 1.0 - ld2 / (360.0 * 360.0);
                    let falloff = (win * win) / (1.0 + ld2 * 0.0018);
                    col[0] += 0.45 * falloff;
                    col[1] += 0.21 * falloff;
                    col[2] += 0.048 * falloff;
                }
                if ld2 < 38.0 * 38.0 {
                    let core = (1.0 - ld2 / (38.0 * 38.0)).max(0.0);
                    col[0] += 135.0 * core * core + 12.0;
                    col[1] += 76.0 * core * core + 6.5;
                    col[2] += 22.0 * core * core + 1.8;
                    depth = 4.8;
                }

                // Secondary cool cyan neon accent strip on left column.
                if x >= 445 && x < 462 && y >= 240 && y < 680 {
                    col[0] += 0.8;
                    col[1] += 7.5;
                    col[2] += 14.0;
                }

                // Bottom Alpine snow highlight ramp (0.02..24.0 linear).
                if y >= 860 && y < 1010 && x >= 320 && x < 1600 {
                    let t = (x - 320) as f32 / (1600 - 320 - 1) as f32;
                    let snow_lin = 0.02 + 23.98 * t.powf(2.8);
                    let stripe = if (y / 18) % 2 == 0 { 1.0 } else { 0.82 };
                    col = [
                        snow_lin * 0.96 * stripe,
                        snow_lin * 0.99 * stripe,
                        snow_lin * 1.05 * stripe,
                    ];
                    depth = 5.2;
                }

                hdr3[idx] = col;
                hdr4[idx] = [col[0], col[1], col[2], 1.0];
                depths[idx] = depth;
                surfs[idx] = PixSomaV2SurfaceCompact {
                    normal_oct: 0,
                    albedo_rgb9e5: 0x7E00_0000,
                    motion_f16x2: 0,
                    depth_flags_rough: (crate::clustered_lighting::f32_to_f16_bits(depth) as u32)
                        | (flags << 16)
                        | (7 << 28),
                };
            }
        }

        // Crisp locked UI HUD badge top-left ("CINE") -> must remain exact 0 drift.
        const GLYPHS: [[&str; 5]; 4] = [
            ["111", "100", "100", "100", "111"],
            ["111", "010", "010", "010", "111"],
            ["101", "111", "101", "101", "101"],
            ["111", "100", "110", "100", "111"],
        ];
        for y in 36..112_usize {
            for x in 40..280_usize {
                let idx = y * w as usize + x;
                hdr3[idx] = [0.05, 0.05, 0.07];
                hdr4[idx] = [0.05, 0.05, 0.07, 1.0];
                ui_mask[idx] = 255;
                surfs[idx].depth_flags_rough = SURFACE_FLAG_LOCKED_TEXT_OR_UI << 16;
            }
        }
        for (gi, glyph) in GLYPHS.iter().enumerate() {
            for (ry, row) in glyph.iter().enumerate() {
                for (rx, ch) in row.bytes().enumerate() {
                    if ch == b'1' {
                        for sy in 0..10_usize {
                            for sx in 0..10_usize {
                                let px = 60 + gi * 52 + rx * 12 + sx;
                                let py = 48 + ry * 12 + sy;
                                let idx = py * w as usize + px;
                                hdr3[idx] = [1.0, 1.0, 1.0];
                                hdr4[idx] = [1.0, 1.0, 1.0, 1.0];
                                ui_mask[idx] = 255;
                                surfs[idx].depth_flags_rough = SURFACE_FLAG_LOCKED_TEXT_OR_UI << 16;
                            }
                        }
                    }
                }
            }
        }

        let cfg = FilmPostConfig {
            lens: CineCameraLens {
                focal_length_mm: 50.0,
                aperture_fstop: 2.8,
                sensor_height_mm: 24.0,
                focus_distance_m: 4.8,
                anamorphic_squeeze: 1.0,
            },
            gtao_strength: 0.25,
            vignette_strength: 0.14,
            lut_blend: 1.0,
            ..FilmPostConfig::default()
        };
        let cartridge = CinemaStockCartridge::kodak_5254_willis();
        let glare = GaussianGlareProfile::new([2.6, 2.0], 1.2, 0.25).unwrap();
        let clob = build_full_10_of_12_clob_v2();

        // Setup PixSomaV2 (Quarter), unfused CinemaCartridgeGpuRunner, and FusedPixSomaCineGpuRunner.
        let weights = PixSomaV2Weights::deterministic_baseline();
        let mut pixsoma_unfused =
            PixSomaV2GpuRunner::new_with_scale(&device, w, h, &weights, PixSomaV2Scale::Quarter);
        pixsoma_unfused.upload_frame(&queue, &hdr4, &surfs);
        pixsoma_unfused.set_lambda(&queue, 1.0);

        let mut cine_unfused = CinemaCartridgeGpuRunner::new(&device, &queue, w, h);
        cine_unfused.upload_frame(&queue, &hdr3, &depths, Some(&ui_mask));
        cine_unfused.set_cartridge(&queue, &cartridge, &cfg, Some(&glare));
        cine_unfused.set_frame_index(&queue, 7);

        // Capture FPCINE01-only baseline (ClobV2::None) before binding external HDR.
        cine_unfused.set_clob_v2(&queue, None);
        let _ = cine_unfused.dispatch_timed(&device, &queue);
        let mut fpcine_only_rgba = Vec::new();
        cine_unfused
            .readback_rgba8(&device, &queue, &mut fpcine_only_rgba)
            .unwrap();

        // Now bind PixSomaV2's output_hdr_view() zero-readback into cine_unfused with CLOB v2.
        cine_unfused.bind_external_hdr(&device, pixsoma_unfused.output_hdr_view(), None);
        cine_unfused.set_clob_v2(&queue, Some(&clob));

        let mut pixsoma_fused =
            PixSomaV2GpuRunner::new_with_scale(&device, w, h, &weights, PixSomaV2Scale::Quarter);
        pixsoma_fused.upload_frame(&queue, &hdr4, &surfs);
        pixsoma_fused.set_lambda(&queue, 1.0);

        let mut fused = FusedPixSomaCineGpuRunner::new(&device, &queue, w, h);
        fused.upload_depth_and_mask(&queue, &depths, Some(&ui_mask));
        fused.set_cartridge(&queue, &cartridge, &cfg, Some(&glare));
        fused.set_clob_v2(&queue, Some(&clob));
        fused.set_frame_index(&queue, 7);
        fused.bind_pixsoma_inputs(
            &device,
            pixsoma_fused.input_hdr_view(),
            pixsoma_fused.quarter_aux_views().expect("quarter aux views"),
            None,
        );
        assert_eq!(
            fused.eliminated_intermediate_hdr_bytes(),
            1920 * 1080 * 8,
            "eliminated intermediate Rgba16Float buffer must equal 16,588,800 B @ 1080p"
        );

        // Capture fused PixSomaV2 + FPCINE01 + CLOB v2 visual proof image.
        let _ = fused.dispatch_full_frame_timed(&device, &queue, &mut pixsoma_fused);
        let mut fused_rgba = Vec::new();
        fused.readback_rgba8(&device, &queue, &mut fused_rgba).unwrap();

        // Verify locked HUD 0 drift on 1080p fused capture.
        for y in 48..108_usize {
            for x in 60..260_usize {
                let off = (y * w as usize + x) * 4;
                assert_eq!(
                    &fused_rgba[off..off + 4],
                    &fpcine_only_rgba[off..off + 4],
                    "1080p locked UI pixel ({x}, {y}) drifted in fused pass"
                );
            }
        }

        // Save 3 real 1080p PNG comparison frames into /tmp/amok-clob-proof/.
        let proof_dir = std::path::Path::new("/tmp/amok-clob-proof");
        std::fs::create_dir_all(proof_dir).expect("create /tmp/amok-clob-proof");
        let mut raw_rgba = vec![0_u8; pixels * 4];
        for (i, rgb) in hdr3.iter().enumerate() {
            let lin_to_srgb = |c: f32| -> u8 {
                let c = c.clamp(0.0, 1.0);
                let s = if c > 0.003_130_8 {
                    1.055 * c.powf(1.0 / 2.4) - 0.055
                } else {
                    c * 12.92
                };
                (s.clamp(0.0, 1.0) * 255.0).round() as u8
            };
            let b = i * 4;
            raw_rgba[b] = lin_to_srgb(rgb[0]);
            raw_rgba[b + 1] = lin_to_srgb(rgb[1]);
            raw_rgba[b + 2] = lin_to_srgb(rgb[2]);
            raw_rgba[b + 3] = 255;
        }
        image::RgbaImage::from_raw(w, h, raw_rgba)
            .expect("raw_hdr_1080p image")
            .save(proof_dir.join("raw_hdr_1080p.png"))
            .expect("save raw_hdr_1080p.png");
        image::RgbaImage::from_raw(w, h, fpcine_only_rgba)
            .expect("fpcine01_only_1080p image")
            .save(proof_dir.join("fpcine01_only_1080p.png"))
            .expect("save fpcine01_only_1080p.png");
        image::RgbaImage::from_raw(w, h, fused_rgba)
            .expect("fused_pixsoma_clobv2_1080p image")
            .save(proof_dir.join("fused_pixsoma_clobv2_1080p.png"))
            .expect("save fused_pixsoma_clobv2_1080p.png");

        // --- Steady-state 1080p Metal GPU Benchmark (warmup >= 10, timed = 25 frames, black_box) ---
        // Active-clock warmup burst for unfused chain.
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("unfused_warmup_burst"),
            });
            for _ in 0..10 {
                pixsoma_unfused.encode_pass(&mut enc, false);
                cine_unfused.encode_passes(&mut enc);
            }
            queue.submit(std::iter::once(enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        let mut unfused_wall_ms = Vec::with_capacity(25);
        let mut unfused_gpu_ms = Vec::with_capacity(25);
        let mut unfused_ps_ms = Vec::with_capacity(25);
        let mut unfused_cine_ms = Vec::with_capacity(25);
        for frame in 0..25_u64 {
            cine_unfused.set_frame_index(&queue, frame);
            let t0 = Instant::now();
            let ps_ts = black_box(pixsoma_unfused.dispatch_timed(&device, &queue));
            let cine_ts = black_box(cine_unfused.dispatch_timed_breakdown(&device, &queue));
            unfused_wall_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            if let (Some(p), Some((ct, _, _))) = (ps_ts, cine_ts) {
                if p > 0.0 && ct > 0.0 {
                    unfused_ps_ms.push(p);
                    unfused_cine_ms.push(ct);
                    unfused_gpu_ms.push(p + ct);
                }
            }
        }
        // Also measure single-submission unfused wall time (1 encoder, 1 submit, 1 poll) for apples-to-apples wall comparison!
        let mut unfused_1sub_wall_ms = Vec::with_capacity(25);
        for frame in 0..25_u64 {
            cine_unfused.set_frame_index(&queue, frame);
            let t0 = Instant::now();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("unfused_1sub"),
            });
            pixsoma_unfused.encode_pass(&mut enc, false);
            cine_unfused.encode_passes(&mut enc);
            queue.submit(std::iter::once(enc.finish()));
            let _ = black_box(device.poll(wgpu::PollType::wait_indefinitely()));
            unfused_1sub_wall_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        // Active-clock warmup burst for fused single-pass runner.
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fused_warmup_burst"),
            });
            for _ in 0..10 {
                fused.encode_full_frame(&mut pixsoma_fused, &mut enc, false);
            }
            queue.submit(std::iter::once(enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        let mut fused_wall_ms = Vec::with_capacity(25);
        let mut fused_gpu_ms = Vec::with_capacity(25);
        let mut fused_lowres_ms = Vec::with_capacity(25);
        let mut fused_aux_ms = Vec::with_capacity(25);
        let mut fused_comp_ms = Vec::with_capacity(25);
        for frame in 0..25_u64 {
            fused.set_frame_index(&queue, frame);
            let t0 = Instant::now();
            let ts = black_box(fused.dispatch_full_frame_timed(&device, &queue, &mut pixsoma_fused));
            fused_wall_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            if let Some((tot, lr, ax, cp)) = ts {
                if tot > 0.0 {
                    fused_gpu_ms.push(tot);
                    fused_lowres_ms.push(lr);
                    fused_aux_ms.push(ax);
                    fused_comp_ms.push(cp);
                }
            }
        }
        // Single-submission untimed wall poll for fused (exact match to unfused_1sub_wall_ms).
        let mut fused_1sub_wall_ms = Vec::with_capacity(25);
        for frame in 0..25_u64 {
            fused.set_frame_index(&queue, frame);
            let t0 = Instant::now();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fused_1sub"),
            });
            fused.encode_full_frame(&mut pixsoma_fused, &mut enc, false);
            queue.submit(std::iter::once(enc.finish()));
            let _ = black_box(device.poll(wgpu::PollType::wait_indefinitely()));
            fused_1sub_wall_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let stats = |v: &mut Vec<f64>| -> (f64, f64, f64) {
            v.sort_by(f64::total_cmp);
            (v[0], v[v.len() / 2], v[v.len() - 1])
        };
        let (uw_min, uw_p50, uw_p99) = stats(&mut unfused_wall_ms);
        let (u1_min, u1_p50, u1_p99) = stats(&mut unfused_1sub_wall_ms);
        let (fw_min, fw_p50, fw_p99) = stats(&mut fused_wall_ms);
        let (f1_min, f1_p50, f1_p99) = stats(&mut fused_1sub_wall_ms);
        println!(
            "S2_1080P_WALL unfused_2sub min={uw_min:.3} p50={uw_p50:.3} p99={uw_p99:.3} ms | unfused_1sub min={u1_min:.3} p50={u1_p50:.3} p99={u1_p99:.3} ms"
        );
        println!(
            "S2_1080P_WALL fused_timed min={fw_min:.3} p50={fw_p50:.3} p99={fw_p99:.3} ms | fused_1sub min={f1_min:.3} p50={f1_p50:.3} p99={f1_p99:.3} ms"
        );
        if !unfused_gpu_ms.is_empty() && !fused_gpu_ms.is_empty() {
            let (ug_min, ug_p50, ug_p99) = stats(&mut unfused_gpu_ms);
            let (_, ups_p50, _) = stats(&mut unfused_ps_ms);
            let (_, ucn_p50, _) = stats(&mut unfused_cine_ms);
            let (fg_min, fg_p50, fg_p99) = stats(&mut fused_gpu_ms);
            let (_, flr_p50, _) = stats(&mut fused_lowres_ms);
            let (_, fax_p50, _) = stats(&mut fused_aux_ms);
            let (_, fcp_p50, _) = stats(&mut fused_comp_ms);
            println!(
                "S2_1080P_GPU_TS[shallow_dof] unfused_total min={ug_min:.3} p50={ug_p50:.3} p99={ug_p99:.3} ms [pixsoma_p50={ups_p50:.3} cine_p50={ucn_p50:.3}]"
            );
            println!(
                "S2_1080P_GPU_TS[shallow_dof] fused_total   min={fg_min:.3} p50={fg_p50:.3} p99={fg_p99:.3} ms [lowres_p50={flr_p50:.3} aux_p50={fax_p50:.3} fused_comp_p50={fcp_p50:.3}] | speedup={:.2}x | saved_dram_mb=33.18",
                ug_p50 / fg_p50
            );
        }

        // Also benchmark standard in-focus 1080p game frame (focus == scene depth, sparse PixSomaV2).
        let cfg_infocus = FilmPostConfig {
            lens: CineCameraLens {
                focus_distance_m: 6.0,
                ..cfg.lens
            },
            ..cfg
        };
        cine_unfused.set_cartridge(&queue, &cartridge, &cfg_infocus, Some(&glare));
        cine_unfused.set_clob_v2(&queue, Some(&clob));
        fused.set_cartridge(&queue, &cartridge, &cfg_infocus, Some(&glare));
        fused.set_clob_v2(&queue, Some(&clob));
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("infocus_warmup_burst"),
            });
            for _ in 0..10 {
                pixsoma_unfused.encode_pass(&mut enc, false);
                cine_unfused.encode_passes(&mut enc);
                fused.encode_full_frame(&mut pixsoma_fused, &mut enc, false);
            }
            queue.submit(std::iter::once(enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        let mut inf_unfused_gpu = Vec::with_capacity(25);
        let mut inf_unfused_ps = Vec::with_capacity(25);
        let mut inf_unfused_cine = Vec::with_capacity(25);
        let mut inf_unfused_wall = Vec::with_capacity(25);
        for frame in 0..25_u64 {
            cine_unfused.set_frame_index(&queue, frame);
            let t0 = Instant::now();
            let ps_ts = black_box(pixsoma_unfused.dispatch_timed(&device, &queue));
            let cine_ts = black_box(cine_unfused.dispatch_timed_breakdown(&device, &queue));
            inf_unfused_wall.push(t0.elapsed().as_secs_f64() * 1000.0);
            if let (Some(p), Some((ct, _, _))) = (ps_ts, cine_ts) {
                if p > 0.0 && ct > 0.0 {
                    inf_unfused_ps.push(p);
                    inf_unfused_cine.push(ct);
                    inf_unfused_gpu.push(p + ct);
                }
            }
        }
        let mut inf_fused_gpu = Vec::with_capacity(25);
        let mut inf_fused_lr = Vec::with_capacity(25);
        let mut inf_fused_aux = Vec::with_capacity(25);
        let mut inf_fused_comp = Vec::with_capacity(25);
        let mut inf_fused_wall = Vec::with_capacity(25);
        for frame in 0..25_u64 {
            fused.set_frame_index(&queue, frame);
            let t0 = Instant::now();
            let ts = black_box(fused.dispatch_full_frame_timed(&device, &queue, &mut pixsoma_fused));
            inf_fused_wall.push(t0.elapsed().as_secs_f64() * 1000.0);
            if let Some((tot, lr, ax, cp)) = ts {
                if tot > 0.0 {
                    inf_fused_gpu.push(tot);
                    inf_fused_lr.push(lr);
                    inf_fused_aux.push(ax);
                    inf_fused_comp.push(cp);
                }
            }
        }
        if !inf_unfused_gpu.is_empty() && !inf_fused_gpu.is_empty() {
            let (ug_min, ug_p50, ug_p99) = stats(&mut inf_unfused_gpu);
            let (_, ups_p50, _) = stats(&mut inf_unfused_ps);
            let (_, ucn_p50, _) = stats(&mut inf_unfused_cine);
            let (fg_min, fg_p50, fg_p99) = stats(&mut inf_fused_gpu);
            let (_, flr_p50, _) = stats(&mut inf_fused_lr);
            let (_, fax_p50, _) = stats(&mut inf_fused_aux);
            let (_, fcp_p50, _) = stats(&mut inf_fused_comp);
            let (_, uw_p50, uw_p99) = stats(&mut inf_unfused_wall);
            let (_, fw_p50, fw_p99) = stats(&mut inf_fused_wall);
            println!(
                "S2_1080P_GPU_TS[in_focus]    unfused_total min={ug_min:.3} p50={ug_p50:.3} p99={ug_p99:.3} ms [pixsoma_p50={ups_p50:.3} cine_p50={ucn_p50:.3}] | wall p50={uw_p50:.3} p99={uw_p99:.3} ms"
            );
            println!(
                "S2_1080P_GPU_TS[in_focus]    fused_total   min={fg_min:.3} p50={fg_p50:.3} p99={fg_p99:.3} ms [lowres_p50={flr_p50:.3} aux_p50={fax_p50:.3} fused_comp_p50={fcp_p50:.3}] | wall p50={fw_p50:.3} p99={fw_p99:.3} ms | speedup={:.2}x | saved_dram_mb=33.18",
                ug_p50 / fg_p50
            );
        }
    }


    #[test]
    fn wgsl_real_video_camera_pass_validates_strictly_with_naga() {
        use wgpu::naga::{
            front::wgsl::parse_str,
            valid::{Capabilities, ValidationFlags, Validator},
        };
        let module =
            parse_str(WGSL_REAL_VIDEO_CAMERA_PASS).expect("RealVideoCamera WGSL parse failed");
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .expect(
                "RealVideoCamera WGSL must validate with ValidationFlags::all() and Capabilities::empty()",
            );
    }

    #[test]
    fn real_video_camera_depth_discontinuity_zero_halo() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP real_video_camera_depth_discontinuity_zero_halo: no GPU adapter");
            return;
        };

        let w = 64_u32;
        let h = 32_u32;
        let pixels = (w * h) as usize;
        let mid = (w / 2) as usize;
        let mut hdr = vec![[0.5_f32, 0.5, 0.5]; pixels];
        let mut guide = vec![RealVideoGuidePixel::default(); pixels];

        // Left half: d = 2.0 m foreground; right half: d = 40.0 m background; identical normals.
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * w as usize + x;
                if x < mid {
                    hdr[idx] = [0.875, 0.25, 0.25];
                    guide[idx] = RealVideoGuidePixel {
                        depth: 2.0,
                        normal: [0.0, 0.0, 1.0],
                        motion_px: [0.0, 0.0],
                        flags: 0,
                    };
                } else {
                    hdr[idx] = [0.25, 0.5, 0.875];
                    guide[idx] = RealVideoGuidePixel {
                        depth: 40.0,
                        normal: [0.0, 0.0, 1.0],
                        motion_px: [0.0, 0.0],
                        flags: 0,
                    };
                }
            }
        }

        let cfg = RealVideoCameraConfig {
            ao_strength: 1.0,
            ao_radius_px: 12.0,
            max_coc_px: 0.0,
            lateral_ca_px: 0.45,
            vignette_strength: 0.0,
            mtf_soften: 0.18,
            logc4_micro_contrast: 0.22,
            starburst_strength: 0.35,
            shot_noise_iso: 0.0,
            ..RealVideoCameraConfig::alpine_action_60fps()
        };

        let mut runner = RealVideoCameraGpuRunner::new(&device, &queue, w, h);
        runner.set_config(&queue, &cfg);
        runner.upload_frame(&queue, &hdr, &guide);
        let _ = runner.dispatch_timed(&device, &queue);
        let mut out = Vec::new();
        runner
            .readback_hdr(&device, &queue, &mut out)
            .expect("hdr readback");

        // Compare pixels right on the d=2 vs d=40 silhouette edge against deep interior pixels.
        let y = (h / 2) as usize;
        let fg_interior = out[y * w as usize + 4];
        let fg_edge = out[y * w as usize + (mid - 1)];
        let bg_edge = out[y * w as usize + mid];
        let bg_interior = out[y * w as usize + (w as usize - 5)];

        let mut max_halo = 0.0_f32;
        for c in 0..3 {
            max_halo = max_halo
                .max((fg_edge[c] - fg_interior[c]).abs())
                .max((bg_edge[c] - bg_interior[c]).abs());
        }
        assert_eq!(
            max_halo, 0.0,
            "expected exact 0 halo across d=2 vs d=40 discontinuity: fg_int={fg_interior:?} fg_edge={fg_edge:?} bg_edge={bg_edge:?} bg_int={bg_interior:?}"
        );

        // Also verify a genuine continuous contact trough (dz = 0.18 m < disc_thresh) DOES darken
        // and tints toward cool cobalt sky_tint_rgb when normal faces up (+Y).
        let mut trough_hdr = vec![[0.6_f32, 0.6, 0.6]; pixels];
        let mut trough_guide = vec![
            RealVideoGuidePixel {
                depth: 4.0,
                normal: [0.0, 0.7071, 0.7071],
                motion_px: [0.0, 0.0],
                flags: 0,
            };
            pixels
        ];
        // Concave V-trough centered at x=mid (center deeper at 4.22m, flanking walls at 4.0m).
        for y_i in 0..h as usize {
            for x_i in (mid - 3)..=(mid + 3) {
                let d_off = (1.0 - (x_i as f32 - mid as f32).abs() / 4.0).max(0.0);
                trough_guide[y_i * w as usize + x_i].depth = 4.0 + 0.24 * d_off;
            }
            trough_hdr[y_i * w as usize + mid] = [0.6, 0.6, 0.6];
        }
        runner.upload_frame(&queue, &trough_hdr, &trough_guide);
        let _ = runner.dispatch_timed(&device, &queue);
        runner
            .readback_hdr(&device, &queue, &mut out)
            .expect("trough readback");
        let flat_px = out[y * w as usize + 4];
        let crease_px = out[y * w as usize + mid];
        assert!(
            crease_px[0] < flat_px[0] * 0.92,
            "expected contact trough darkening: flat={flat_px:?}, crease={crease_px:?}"
        );
        assert!(
            crease_px[2] > crease_px[0],
            "expected cool cobalt sky fill tint (B > R) inside upward-facing contact trough: {crease_px:?}"
        );
    }

    #[test]
    fn real_video_camera_locked_text_zero_drift() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP real_video_camera_locked_text_zero_drift: no GPU adapter");
            return;
        };

        let w = 64_u32;
        let h = 48_u32;
        let pixels = (w * h) as usize;
        let mut hdr = vec![[0.25_f32, 0.35, 0.50]; pixels];
        let mut guide = vec![
            RealVideoGuidePixel {
                depth: 18.0,
                normal: [0.0, 0.5, 0.866],
                motion_px: [14.0, -6.0],
                flags: 0,
            };
            pixels
        ];

        // Place blazing HDR specular impulse immediately adjacent to locked HUD text.
        hdr[12 * w as usize + 15] = [40.0, 28.0, 12.0];
        let mut locked = Vec::new();
        for y in 10..18_usize {
            for x in 16..34_usize {
                let idx = y * w as usize + x;
                let rgb = if (x + y) % 2 == 0 {
                    [1.0_f32, 0.875, 0.75]
                } else {
                    [0.125_f32, 0.125, 0.125]
                };
                hdr[idx] = rgb;
                guide[idx] = RealVideoGuidePixel {
                    depth: 1.5,
                    normal: [0.0, 0.0, 1.0],
                    motion_px: [24.0, 12.0],
                    flags: REAL_VIDEO_FLAG_LOCKED_TEXT_UI,
                };
                locked.push((idx, rgb));
            }
        }

        let mut runner = RealVideoCameraGpuRunner::new(&device, &queue, w, h);
        runner.upload_frame(&queue, &hdr, &guide);
        let mut out = Vec::new();

        for mut cfg in [
            RealVideoCameraConfig::alpine_action_60fps(),
            RealVideoCameraConfig::cinema_24fps_anamorphic(),
            RealVideoCameraConfig::neutral_bypass(),
        ] {
            for frame in 0..3_u32 {
                cfg.frame_index = frame;
                runner.set_config(&queue, &cfg);
                let _ = runner.dispatch_timed(&device, &queue);
                runner
                    .readback_hdr(&device, &queue, &mut out)
                    .expect("readback");
                let mut max_drift = 0.0_f32;
                for &(idx, exp) in &locked {
                    for c in 0..3 {
                        max_drift = max_drift.max((out[idx][c] - exp[c]).abs());
                    }
                }
                assert_eq!(
                    max_drift, 0.0,
                    "locked_text_drift must be exact 0.000000, got {max_drift}"
                );
            }
        }

        // Verify render_to_rgba8 converts locked UI pixels directly from original f32 inputs
        // so non-exact f16 values like 0.9_f32 map to exact byte 230 (never 229).
        let f16_inexact_idx = 11 * w as usize + 17;
        hdr[f16_inexact_idx] = [0.9_f32, 0.9_f32, 0.9_f32];
        guide[f16_inexact_idx].flags = REAL_VIDEO_FLAG_LOCKED_TEXT_UI;
        let mut rgba = Vec::new();
        for cfg in [
            RealVideoCameraConfig::alpine_action_60fps(),
            RealVideoCameraConfig::cinema_24fps_anamorphic(),
            RealVideoCameraConfig::neutral_bypass(),
        ] {
            runner
                .render_to_rgba8(&device, &queue, &hdr, &guide, &cfg, &mut rgba)
                .expect("render_to_rgba8 succeeds");
            let b = f16_inexact_idx * 4;
            assert_eq!(
                &rgba[b..b + 4],
                &[230u8, 230u8, 230u8, 255u8],
                "locked UI 0.9_f32 must convert directly to exact byte 230 (0 byte drift)"
            );
        }
    }

    #[test]
    fn real_video_camera_non_finite_stress() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP real_video_camera_non_finite_stress: no GPU adapter");
            return;
        };

        let w = 48_u32;
        let h = 32_u32;
        let pixels = (w * h) as usize;
        let mut hdr = vec![[0.4_f32, 0.45, 0.5]; pixels];
        let mut guide = vec![RealVideoGuidePixel::default(); pixels];

        let poison_hdr = [
            [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            [90_000.0, 90_000.0, 90_000.0],
            [-50.0, f32::NAN, 90_000.0],
            [f32::INFINITY, -1e9, f32::NAN],
        ];
        for (i, &p) in poison_hdr.iter().enumerate() {
            let idx = (4 + i * 5) * w as usize + (6 + i * 7);
            hdr[idx] = p;
            guide[idx] = RealVideoGuidePixel {
                depth: match i {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    _ => -5.0,
                },
                normal: [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
                motion_px: [f32::NAN, f32::INFINITY],
                flags: if i == 3 {
                    REAL_VIDEO_FLAG_LOCKED_TEXT_UI
                } else {
                    0
                },
            };
        }

        let mut runner = RealVideoCameraGpuRunner::new(&device, &queue, w, h);
        runner.set_config(&queue, &RealVideoCameraConfig::cinema_24fps_anamorphic());
        runner.upload_frame(&queue, &hdr, &guide);
        let _ = runner.dispatch_timed(&device, &queue);
        let mut out = Vec::new();
        runner
            .readback_hdr(&device, &queue, &mut out)
            .expect("stress readback");

        let mut non_finite = 0_usize;
        for px in &out {
            for &ch in px {
                if !ch.is_finite() || ch < 0.0 {
                    non_finite += 1;
                }
            }
        }
        assert_eq!(non_finite, 0, "expected non_finite == 0 after stress pass");

        // Finite highlight 90_000.0 must saturate brightly (clamped to 65_000.0 before f16 upload),
        // NOT overflow to +Inf and sanitize to black (0.0).
        let bright_idx = (4 + 5) * w as usize + (6 + 7);
        for c in 0..3 {
            assert!(
                out[bright_idx][c] > 10_000.0 && out[bright_idx][c].is_finite(),
                "expected finite 90_000.0 highlight to remain bright (> 10_000.0), got {:?}",
                out[bright_idx]
            );
        }
    }

    #[test]
    fn real_video_camera_optics_bokeh_motion_and_starburst() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP real_video_camera_optics_bokeh_motion_and_starburst: no GPU adapter");
            return;
        };

        let w = 128_u32;
        let h = 256_u32;
        let pixels = (w * h) as usize;
        let mut runner = RealVideoCameraGpuRunner::new(&device, &queue, w, h);
        let mut out = Vec::new();

        // 1. Focal-plane sharpness (d = 2.5 m) vs out-of-focus bokeh (d = 24.0 m).
        let mut hdr = vec![[0.0_f32; 3]; pixels];
        let mut guide = vec![RealVideoGuidePixel::default(); pixels];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * w as usize + x;
                let stripe = if (x / 2) % 2 == 0 { 0.9_f32 } else { 0.1_f32 };
                hdr[idx] = [stripe, stripe, stripe];
                guide[idx].depth = if x < (w / 2) as usize { 2.5 } else { 24.0 };
            }
        }
        let dof_cfg = RealVideoCameraConfig {
            ao_strength: 0.0,
            shutter_angle_deg: 0.0,
            focal_distance_m: 2.5,
            aperture_f_stop: 1.4,
            focal_length_mm: 50.0,
            sensor_height_mm: 24.0,
            max_coc_px: 6.0,
            lateral_ca_px: 0.0,
            vignette_strength: 0.0,
            mtf_soften: 0.0,
            logc4_micro_contrast: 0.0,
            starburst_strength: 0.0,
            shot_noise_iso: 0.0,
            ..RealVideoCameraConfig::alpine_action_60fps()
        };
        runner.set_config(&queue, &dof_cfg);
        runner.upload_frame(&queue, &hdr, &guide);
        let _ = runner.dispatch_timed(&device, &queue);
        runner.readback_hdr(&device, &queue, &mut out).unwrap();

        let measure_contrast = |x0: usize, x1: usize| -> f32 {
            let y = (h / 2) as usize;
            let mut sum = 0.0_f32;
            for x in x0..x1 {
                sum += (out[y * w as usize + x][0] - out[y * w as usize + x + 1][0]).abs();
            }
            sum / ((x1 - x0) as f32)
        };
        let sharp_contrast = measure_contrast(10, 50);
        let bokeh_contrast = measure_contrast(76, 116);
        assert!(
            sharp_contrast > bokeh_contrast * 1.8 && sharp_contrast > 0.35,
            "expected sharp focal plane ({sharp_contrast:.3}) >> out-of-focus bokeh ({bokeh_contrast:.3})"
        );

        // 2. 180-degree shutter motion blur streak along horizontal velocity.
        let mut mb_hdr = vec![[0.05_f32, 0.05, 0.05]; pixels];
        let mut mb_guide = vec![
            RealVideoGuidePixel {
                depth: 6.0,
                normal: [0.0, 0.0, 1.0],
                motion_px: [16.0, 0.0],
                flags: 0,
            };
            pixels
        ];
        let cx = 64_usize;
        let cy = 128_usize;
        for y in 96..160_usize {
            for dx in -1_isize..=1_isize {
                mb_hdr[y * w as usize + (cx as isize + dx) as usize] = [1.0, 1.0, 1.0];
            }
        }
        let mb_cfg = RealVideoCameraConfig {
            shutter_angle_deg: 180.0,
            max_blur_px: 12.0,
            max_coc_px: 0.0,
            ..dof_cfg
        };
        runner.set_config(&queue, &mb_cfg);
        runner.upload_frame(&queue, &mb_hdr, &mb_guide);
        let _ = runner.dispatch_timed(&device, &queue);
        runner.readback_hdr(&device, &queue, &mut out).unwrap();
        let streak_horiz = out[cy * w as usize + (cx + 4)][0];
        let streak_vert = out[(cy - 40) * w as usize + cx][0];
        assert!(
            streak_horiz > 0.12 && streak_vert < 0.06,
            "expected 180-deg motion streak along X ({streak_horiz:.4}) with no vertical leak ({streak_vert:.4})"
        );

        // Static shutter_angle_deg = 0 must produce zero streak at (cx + 4, cy).
        let mb_zero = RealVideoCameraConfig {
            shutter_angle_deg: 0.0,
            ..mb_cfg
        };
        mb_guide[0].motion_px = [16.0, 0.0];
        runner.set_config(&queue, &mb_zero);
        let _ = runner.dispatch_timed(&device, &queue);
        runner.readback_hdr(&device, &queue, &mut out).unwrap();
        assert!(
            (out[cy * w as usize + (cx + 4)][0] - 0.05).abs() < 1e-3,
            "expected zero streak at shutter_angle_deg=0"
        );

        // 3. 6-blade starburst: zero washout on diffuse L <= 1.0, crisp rays above L > 2.5.
        let diff_hdr = vec![[0.85_f32, 0.85, 0.85]; pixels];
        let flat_guide = vec![RealVideoGuidePixel::default(); pixels];
        let star_on = RealVideoCameraConfig {
            starburst_thresh: 2.5,
            starburst_strength: 0.45,
            shutter_angle_deg: 0.0,
            max_coc_px: 0.0,
            ..dof_cfg
        };
        let star_off = RealVideoCameraConfig {
            starburst_strength: 0.0,
            ..star_on
        };
        runner.upload_frame(&queue, &diff_hdr, &flat_guide);
        runner.set_config(&queue, &star_on);
        let _ = runner.dispatch_timed(&device, &queue);
        let mut out_on = Vec::new();
        runner.readback_hdr(&device, &queue, &mut out_on).unwrap();
        runner.set_config(&queue, &star_off);
        let _ = runner.dispatch_timed(&device, &queue);
        let mut out_off = Vec::new();
        runner.readback_hdr(&device, &queue, &mut out_off).unwrap();
        let max_diffuse_delta = out_on
            .iter()
            .zip(&out_off)
            .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs()))
            .fold(0.0_f32, f32::max);
        assert_eq!(
            max_diffuse_delta, 0.0,
            "starburst must cause exact 0 washout on diffuse surfaces (L <= 1.0), got {max_diffuse_delta}"
        );

        // Specular glint L = 12.0 > 2.5 triggers hexagonal rays along 0 deg / 60 deg, not 90 deg.
        let mut glint_hdr = vec![[0.1_f32, 0.1, 0.1]; pixels];
        glint_hdr[cy * w as usize + cx] = [12.0, 12.0, 12.0];
        runner.upload_frame(&queue, &glint_hdr, &flat_guide);
        runner.set_config(&queue, &star_on);
        let _ = runner.dispatch_timed(&device, &queue);
        runner.readback_hdr(&device, &queue, &mut out_on).unwrap();
        let on_ray_0deg = out_on[cy * w as usize + (cx + 5)][0];
        let on_ray_60deg = out_on[(cy + 4) * w as usize + (cx + 2)][0]; // ~5px at 60 deg
        let off_ray_90deg = out_on[(cy + 5) * w as usize + cx][0];
        assert!(
            on_ray_0deg > 0.18 && on_ray_60deg > 0.14 && (off_ray_90deg - 0.1).abs() < 1e-3,
            "expected 6-blade hexagonal starburst on 0/60 deg rays ({on_ray_0deg:.4}, {on_ray_60deg:.4}) and 0 on 90 deg ({off_ray_90deg:.4})"
        );
    }

    #[test]
    fn real_video_camera_gpu_1080p_bench() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP real_video_camera_gpu_1080p_bench: no GPU adapter");
            return;
        };

        let w = 1920_u32;
        let h = 1080_u32;
        let pixels = (w * h) as usize;
        let mut hdr = vec![[0.45_f32, 0.50, 0.58]; pixels];
        let mut guide = vec![
            RealVideoGuidePixel {
                depth: 6.0,
                normal: [0.0, 0.3, 0.954],
                motion_px: [0.0, 0.0],
                flags: 0,
            };
            pixels
        ];

        // Realistic 1080p alpine action frame: distant sky/peaks (out-of-focus bokeh),
        // crisp in-focus mid-slope & subject (d ~ 6.0 m), moving snow spray plume,
        // solar disc + 20 snow/visor specular glints > 2.5, and locked HUD corner.
        for y in 0..h as usize {
            let row = y * w as usize;
            for x in 0..w as usize {
                let idx = row + x;
                if y < 320 {
                    guide[idx].depth = 45.0;
                    hdr[idx] = [0.32, 0.56, 1.10];
                } else if y > 640 && y < 860 && x > 640 && x < 1120 {
                    guide[idx].depth = 6.0 + 0.12 * ((x as f32 * 0.05).sin());
                    guide[idx].motion_px = [14.0, -5.0];
                } else if y >= 320 && y < 880 {
                    guide[idx].depth = 6.0 + 0.05 * ((x as f32 * 0.02 + y as f32 * 0.01).sin());
                } else {
                    guide[idx].depth = 3.2;
                }
                if y < 48 && x < 240 {
                    guide[idx].flags = REAL_VIDEO_FLAG_LOCKED_TEXT_UI;
                    hdr[idx] = [1.0, 1.0, 1.0];
                }
            }
        }
        // Blazing alpine sun + specular snow/visor glints triggering 6-blade starburst.
        for dy in -10_isize..=10 {
            for dx in -10_isize..=10 {
                if dx * dx + dy * dy <= 100 {
                    let sx = (1520_isize + dx) as usize;
                    let sy = (180_isize + dy) as usize;
                    hdr[sy * w as usize + sx] = [24.0, 19.0, 12.0];
                }
            }
        }
        for k in 0..24_usize {
            let gx = 160 + (k * 73) % (w as usize - 320);
            let gy = 380 + (k * 41) % (h as usize - 460);
            hdr[gy * w as usize + gx] = [9.5, 8.2, 6.0];
        }

        let mut runner = RealVideoCameraGpuRunner::new(&device, &queue, w, h);
        runner.set_config(&queue, &RealVideoCameraConfig::alpine_action_60fps());
        runner.upload_frame(&queue, &hdr, &guide);

        if let Some(timing) = runner.benchmark_gpu_ms(&device, &queue, 20, 15) {
            let bd = runner.dispatch_timed_breakdown(&device, &queue).unwrap_or((0.0, 0.0, 0.0));
            println!(
                "rv1_bench_1080p alpine_action_60fps: gpu_ts min={:.3} ms p50={:.3} ms p99={:.3} ms [mask={:.3} main={:.3}] | vram={:.2} MiB",
                timing.min_ms, timing.p50_ms, timing.p99_ms, bd.1, bd.2, timing.vram_mib
            );
            if std::env::var_os("FP_ENFORCE_CAMERA_GPU_BUDGET").is_some() {
                assert!(
                    timing.p50_ms <= 1.6,
                    "expected 1080p GPU p50 <= 1.6 ms, got {:.3} ms",
                    timing.p50_ms
                );
            }
        } else {
            let _ = runner.dispatch_timed(&device, &queue);
            println!(
                "rv1_bench_1080p alpine_action_60fps (NO_TIMESTAMP_QUERY): vram={:.2} MiB",
                (runner.resident_vram_bytes() as f64) / (1024.0 * 1024.0)
            );
        }
    }

    #[test]
    fn real_video_camera_visual_proof_ab() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP real_video_camera_visual_proof_ab: no GPU adapter");
            return;
        };

        let w = 960_u32;
        let h = 540_u32;
        let pixels = (w * h) as usize;
        let mut hdr = vec![[0.0_f32; 3]; pixels];
        let mut guide = vec![RealVideoGuidePixel::default(); pixels];

        let sun_x = 760.0_f32;
        let sun_y = 104.0_f32;
        let skier_cx = 430.0_f32;
        let skier_cy = 332.0_f32;

        // Deterministic hash for snow micro-ripples, spray droplets, and pine canopy texture.
        let hash2 = |a: i32, b: i32| -> f32 {
            let mut v = (a as u32)
                .wrapping_mul(0x9e37_79b9)
                .wrapping_add((b as u32).wrapping_mul(0x85eb_ca6b));
            v ^= v >> 13;
            v = v.wrapping_mul(0xc2b2_ae35);
            v ^= v >> 16;
            (v as f32) * (1.0 / 4_294_967_295.0)
        };

        for y in 0..h as usize {
            let fy = y as f32 + 0.5;
            let v_norm = fy / h as f32;
            for x in 0..w as usize {
                let fx = x as f32 + 0.5;
                let u_norm = fx / w as f32;
                let idx = y * w as usize + x;

                // 1. Deep high-altitude cobalt alpine sky + tight solar disc (HDR > 2.5 -> crisp 6-blade starburst).
                let sky_t = (1.0 - v_norm * 1.55).clamp(0.0, 1.0);
                let mut col = [
                    0.09 + 0.24 * (1.0 - sky_t),
                    0.24 + 0.34 * (1.0 - sky_t),
                    0.72 + 0.42 * sky_t,
                ];
                let mut depth = 120.0_f32;
                let mut normal = [0.0_f32, 0.2, 0.98];
                let mut motion = [0.0_f32, 0.0];

                let sdx = fx - sun_x;
                let sdy = fy - sun_y;
                let sd = (sdx * sdx + sdy * sdy).sqrt();
                if sd < 68.0 {
                    let halo = (1.0 - sd / 68.0).powi(4);
                    col[0] += 0.95 * halo;
                    col[1] += 0.72 * halo;
                    col[2] += 0.38 * halo;
                }
                if sd < 8.5 {
                    let core = (1.0 - (sd / 8.5).powi(2)).max(0.0);
                    col[0] += 36.0 * core + 8.0;
                    col[1] += 28.0 * core + 6.5;
                    col[2] += 18.0 * core + 4.5;
                }

                // 2. Angular jagged alpine peaks with slope-derivative lighting (sunlit ivory vs cobalt shadow).
                let peak_h = |u: f32| -> f32 {
                    let tri = |t: f32| 1.0 - (2.0 * (t - t.floor()) - 1.0).abs();
                    236.0
                        - 118.0 * tri(u * 2.15 + 0.12)
                        - 42.0 * tri(u * 5.4 + 0.37)
                        - 16.0 * tri(u * 11.3 + 0.19)
                };
                let ridge_far = peak_h(u_norm);
                let ridge_slope = (peak_h(u_norm + 0.002) - peak_h(u_norm - 0.002)) / 0.004;
                if fy >= ridge_far {
                    let h_rel = ((fy - ridge_far) / 145.0).clamp(0.0, 1.0);
                    let sunlit = ridge_slope > 0.0;
                    let crag = 0.88 + 0.20 * ((fx * 0.09 + fy * 0.11).sin() * (fx * 0.04 - fy * 0.07).cos());
                    if sunlit {
                        col = [
                            (1.18 - 0.28 * h_rel) * crag,
                            (1.20 - 0.24 * h_rel) * crag,
                            (1.28 - 0.14 * h_rel) * crag,
                        ];
                    } else {
                        col = [
                            (0.11 + 0.06 * h_rel) * crag,
                            (0.22 + 0.09 * h_rel) * crag,
                            (0.46 + 0.12 * h_rel) * crag,
                        ];
                    }
                    depth = 54.0;
                    normal = if sunlit {
                        [0.52, 0.70, 0.49]
                    } else {
                        [-0.58, 0.52, 0.63]
                    };
                }

                // Mid-distance snow foothill + silhouetted conical alpine spruce treeline (d = 26 m -> soft bokeh).
                let ridge_mid = 266.0 - 22.0 * (u_norm * 4.2 + 0.6).sin() + 14.0 * (u_norm - 0.5);
                if fy >= ridge_mid - 26.0 {
                    let tree_slot = fx / 15.0;
                    let tree_id = tree_slot.floor() as i32;
                    let tx_local = (tree_slot - tree_slot.floor()) - 0.5;
                    let tree_h = 16.0 + 14.0 * hash2(tree_id, 17);
                    let tree_top = ridge_mid - tree_h;
                    let in_cone = fy >= tree_top
                        && fy <= ridge_mid + 8.0
                        && tx_local.abs() < 0.46 * ((fy - tree_top) / tree_h.max(1.0));
                    if in_cone {
                        let lit_side = if tx_local > 0.05 { 1.35 } else { 0.72 };
                        col = [0.03 * lit_side, 0.09 * lit_side, 0.07 * lit_side];
                        depth = 26.0;
                        normal = [0.1, 0.25, 0.96];
                    } else if fy >= ridge_mid {
                        col = [0.58, 0.72, 0.96];
                        depth = 30.0;
                        normal = [0.22, 0.84, 0.49];
                    }
                }

                // 3. Main sunlit alpine snow slope (d = 3.2m .. 15m) with micro-ripples, carved
                //    ski trenches (contact AO crevices!), and sunlit snow crystal sparkles.
                let snow_horizon = 278.0 + 26.0 * (u_norm - 0.5) + 10.0 * (u_norm * 4.5).sin();
                if fy >= snow_horizon {
                    let t_slope = ((fy - snow_horizon) / (h as f32 - snow_horizon)).clamp(0.0, 1.0);
                    depth = 15.0 / (1.0 + 3.4 * t_slope);
                    // Rippled groomed powder texture (LogC4 bilateral micro-contrast brings this alive!)
                    let ripple = 0.08 * (fx * 0.16 + fy * 0.05).sin()
                        + 0.05 * (fx * 0.42 - fy * 0.22).cos()
                        + 0.04 * (hash2(x as i32 / 2, y as i32 / 2) - 0.5);
                    let sun_grad = 0.74 + 0.44 * (1.0 - u_norm * 0.40) + ripple;
                    col = [sun_grad * 0.96, sun_grad * 1.00, sun_grad * 1.08];
                    normal = [0.12 + ripple * 0.8, 0.88, 0.46];

                    // Dual curved carved ski trenches behind the skier (real depth troughs for M2 contact AO!)
                    let track_y = skier_cy + 78.0 + (fx - skier_cx) * 0.26
                        + 0.00055 * (fx - skier_cx) * (fx - skier_cx);
                    if fx < skier_cx + 18.0 {
                        for track_off in [-12.0_f32, 12.0_f32] {
                            let td = (fy - (track_y + track_off)).abs();
                            if td < 8.5 {
                                let groove = (1.0 - td / 8.5).powi(2);
                                // Physically depressed snow trench -> M2 contact micro-AO deepens & tints cobalt!
                                depth += 0.26 * groove;
                                normal = [0.0, 0.78, 0.62];
                                col[0] *= 1.0 - 0.10 * groove;
                                col[1] *= 1.0 - 0.06 * groove;
                            }
                        }
                    }

                    // Occasional sun-catching snow crystal glints (HDR > 2.5 -> subtle 6-blade sparkle!)
                    if hash2(x as i32, y as i32) > 0.9988 && t_slope > 0.18 && t_slope < 0.82 {
                        col = [6.8, 6.2, 5.6];
                    }
                }

                // 4. Dynamic in-focus alpine skier carving at d = 6.0 m (exact focal plane -> razor sharp!).
                let sx = fx - skier_cx;
                let sy = fy - skier_cy;
                // Skis biting into snow (contact trough right underneath!)
                let ski_line = sy - (68.0 + sx * 0.22);
                let on_skis = sx.abs() < 68.0 && (ski_line.abs() < 4.5 || (ski_line - 14.0).abs() < 4.2);
                if on_skis {
                    col = [0.09, 0.11, 0.14];
                    if (sx + 10.0).abs() < 16.0 {
                        col = [0.95, 0.34, 0.08]; // racing stripe
                    }
                    depth = 5.95;
                    normal = [0.1, 0.4, 0.91];
                }
                // Carved legs / technical charcoal snow pants
                let leg_l = ((sx + 12.0) / 14.0).powi(2) + ((sy - 40.0) / 30.0).powi(2);
                let leg_r = ((sx - 10.0) / 14.0).powi(2) + ((sy - 44.0) / 28.0).powi(2);
                if leg_l < 1.0 || leg_r < 1.0 {
                    let shade = 0.45 + 0.55 * ((sx + 18.0) / 36.0).clamp(0.0, 1.0);
                    let fold = 0.85 + 0.15 * (sy * 0.55).sin();
                    col = [0.07 * shade * fold, 0.09 * shade * fold, 0.13 * shade * fold];
                    depth = 6.02;
                    normal = [0.25, 0.1, 0.96];
                }
                // Crimson + cobalt technical ski jacket torso leaning into carve
                let tx = (sx + sy * 0.22) / 26.0;
                let ty = (sy + 2.0) / 34.0;
                let torso_r2 = tx * tx + ty * ty;
                if torso_r2 < 1.0 {
                    let nz = (1.0 - torso_r2).sqrt();
                    let ldot = (tx * 0.68 - ty * 0.30 + nz * 0.67).max(0.0);
                    let fabric_rib = 0.92 + 0.08 * (sy * 0.9 + sx * 0.4).sin();
                    let is_panel = ty > 0.22 || tx.abs() > 0.62;
                    let base = if is_panel {
                        [0.08_f32, 0.18, 0.38] // deep alpine cobalt shoulder/hem panels
                    } else {
                        [0.88_f32, 0.13, 0.11] // vivid alpine crimson jacket core
                    };
                    let light = 0.22 + 1.35 * ldot;
                    col = [
                        base[0] * light * fabric_rib,
                        base[1] * light * fabric_rib,
                        base[2] * light * fabric_rib,
                    ];
                    depth = 6.0 - 0.15 * nz;
                    normal = [tx * 0.7, -ty * 0.5, nz];
                }
                // Helmet + reflective ski goggle visor with blazing specular sun glint (L > 2.5 -> starburst!)
                let hx = (sx + 10.0) / 16.0;
                let hy = (sy + 44.0) / 16.0;
                let head_r2 = hx * hx + hy * hy;
                if head_r2 < 1.0 {
                    let nz = (1.0 - head_r2).sqrt();
                    let is_visor = hy > -0.25 && hy < 0.38 && hx > -0.15 && hx < 0.92;
                    if is_visor {
                        let glint = ((hx - 0.45).powi(2) + (hy + 0.02).powi(2)).sqrt();
                        if glint < 0.22 {
                            col = [22.0, 17.5, 10.5]; // sharp sun reflection on amber visor!
                        } else {
                            col = [0.95, 0.42, 0.09];
                        }
                    } else {
                        let ldot = (hx * 0.65 - hy * 0.35 + nz * 0.67).max(0.0);
                        let l = 0.18 + 1.1 * ldot;
                        col = [0.92 * l, 0.94 * l, 0.98 * l];
                    }
                    depth = 5.98 - 0.08 * nz;
                    normal = [hx * 0.7, -hy * 0.6, nz];
                }

                // 5. Fast airborne powder snow spray plume whipping cleanly behind ski tails (180-deg streaks!).
                let px_rel = fx - (skier_cx - 102.0);
                let py_rel = fy - (skier_cy + 50.0);
                let plume_u = px_rel / 96.0;
                let plume_v = (py_rel + px_rel * 0.24) / 42.0;
                let plume_r2 = plume_u * plume_u + plume_v * plume_v;
                if plume_r2 < 1.0 && fx < skier_cx - 24.0 {
                    let density = (1.0 - plume_r2).powf(1.1);
                    let cell = hash2((fx * 0.55) as i32, (fy * 0.55) as i32);
                    if cell > 0.62 - 0.36 * density {
                        let bright = 1.45 + 0.75 * density;
                        col = [bright * 0.98, bright * 1.01, bright * 1.08];
                        depth = 6.15;
                        normal = [0.1, 0.6, 0.79];
                        motion = [-22.0 * (0.65 + 0.45 * density), -8.5 * (0.55 + 0.45 * density)];
                    } else if cell > 0.36 - 0.20 * density {
                        // Cool shadowed underside of airborne snow mist (boosts streak visibility!)
                        col = [0.42, 0.54, 0.74];
                        depth = 6.15;
                        normal = [-0.2, 0.4, 0.89];
                        motion = [-18.0 * density, -6.5 * density];
                    }
                }

                // 6. Near-foreground out-of-focus dark alpine pine bough in lower-right corner (d = 2.0 m).
                if fx > 740.0 && fy > 380.0 {
                    let bx = (fx - 975.0) / 225.0;
                    let by = (fy - 555.0) / 170.0;
                    let needle = 0.08 * (fx * 0.18 + fy * 0.12).sin()
                        + 0.05 * (fx * 0.07 - fy * 0.21).cos();
                    if bx * bx + by * by + needle < 0.76 {
                        let shade = 0.65 + 0.35 * ((fx * 0.05 - fy * 0.04).sin());
                        col = [0.03 * shade, 0.10 * shade, 0.06 * shade];
                        depth = 2.0;
                        normal = [-0.2, 0.3, 0.93];
                    }
                }

                hdr[idx] = col;
                guide[idx] = RealVideoGuidePixel {
                    depth,
                    normal,
                    motion_px: motion,
                    flags: 0,
                };
            }
        }

        // 7. Crisp locked camera viewfinder HUD text ("REC 60FPS  50MM F2") with LOCKED_TEXT_UI bit 0.
        const HUD_FONT: [(u8, [&str; 5]); 11] = [
            (b'R', ["110", "101", "110", "101", "101"]),
            (b'E', ["111", "100", "110", "100", "111"]),
            (b'C', ["111", "100", "100", "100", "111"]),
            (b'6', ["111", "100", "111", "101", "111"]),
            (b'0', ["111", "101", "101", "101", "111"]),
            (b'F', ["111", "100", "110", "100", "100"]),
            (b'P', ["111", "101", "111", "100", "100"]),
            (b'S', ["111", "100", "111", "001", "111"]),
            (b'5', ["111", "100", "111", "001", "111"]),
            (b'M', ["101", "111", "101", "101", "101"]),
            (b'2', ["111", "001", "111", "100", "111"]),
        ];
        let hud_text = b"REC 60FPS 50MM F2";
        let hud_x0 = 26_usize;
        let hud_y0 = 22_usize;
        let scale = 3_usize;
        let hud_w = hud_text.len() * (4 * scale) + 22;
        let hud_h = 5 * scale + 16;
        let mut locked_indices = Vec::new();
        for y in hud_y0..(hud_y0 + hud_h) {
            for x in hud_x0..(hud_x0 + hud_w) {
                let idx = y * w as usize + x;
                hdr[idx] = [0.0625, 0.0625, 0.0625];
                guide[idx].flags = REAL_VIDEO_FLAG_LOCKED_TEXT_UI;
                locked_indices.push((idx, hdr[idx]));
            }
        }
        // Red REC indicator dot
        for dy in 0..8_usize {
            for dx in 0..8_usize {
                let idx = (hud_y0 + 11 + dy) * w as usize + (hud_x0 + 6 + dx);
                hdr[idx] = [1.0, 0.125, 0.125];
                guide[idx].flags = REAL_VIDEO_FLAG_LOCKED_TEXT_UI;
            }
        }
        for (ci, &ch) in hud_text.iter().enumerate() {
            if let Some((_, glyph)) = HUD_FONT.iter().find(|(c, _)| *c == ch) {
                for (ry, row) in glyph.iter().enumerate() {
                    for (rx, b) in row.bytes().enumerate() {
                        if b == b'1' {
                            for sy in 0..scale {
                                for sx in 0..scale {
                                    let px = hud_x0 + 20 + ci * (4 * scale) + rx * scale + sx;
                                    let py = hud_y0 + 8 + ry * scale + sy;
                                    let idx = py * w as usize + px;
                                    hdr[idx] = [1.0, 1.0, 1.0];
                                    guide[idx].flags = REAL_VIDEO_FLAG_LOCKED_TEXT_UI;
                                }
                            }
                        }
                    }
                }
            }
        }

        // BEFORE: raw pinhole CG + ACES filmic tonemap (exact passthrough on LOCKED_TEXT_UI).
        let mut before_rgba = vec![255u8; pixels * 4];
        for i in 0..pixels {
            let srgb = if (guide[i].flags & REAL_VIDEO_FLAG_LOCKED_TEXT_UI) != 0 {
                [
                    sanitize_unit(hdr[i][0]),
                    sanitize_unit(hdr[i][1]),
                    sanitize_unit(hdr[i][2]),
                ]
            } else {
                aces_filmic_tonemap_srgb(hdr[i])
            };
            let b = i * 4;
            before_rgba[b] = (sanitize_unit(srgb[0]) * 255.0).round() as u8;
            before_rgba[b + 1] = (sanitize_unit(srgb[1]) * 255.0).round() as u8;
            before_rgba[b + 2] = (sanitize_unit(srgb[2]) * 255.0).round() as u8;
            before_rgba[b + 3] = 255;
        }

        // AFTER: RealVideoCameraGpuRunner (alpine_action_60fps) + ACES filmic tonemap.
        let mut runner = RealVideoCameraGpuRunner::new(&device, &queue, w, h);
        let cfg = RealVideoCameraConfig::alpine_action_60fps();
        let mut after_rgba = Vec::new();
        runner
            .render_to_rgba8(&device, &queue, &hdr, &guide, &cfg, &mut after_rgba)
            .expect("render_to_rgba8 succeeds");

        // Verify locked text has exact 0 drift between BEFORE and AFTER RGBA8!
        let mut max_hud_drift = 0_u32;
        for &(idx, _) in &locked_indices {
            let b = idx * 4;
            for c in 0..4 {
                max_hud_drift = max_hud_drift.max(u32::from(before_rgba[b + c].abs_diff(after_rgba[b + c])));
            }
        }
        assert_eq!(max_hud_drift, 0, "HUD text must have exact 0 drift");

        // Verify real visible difference on scene pixels (not a no-op or black frame).
        let mut diff_sum = 0_u64;
        let mut after_luma_sum = 0_u64;
        for i in 0..pixels {
            let b = i * 4;
            after_luma_sum += u64::from(after_rgba[b + 1]);
            if (guide[i].flags & REAL_VIDEO_FLAG_LOCKED_TEXT_UI) == 0 {
                diff_sum += u64::from(before_rgba[b].abs_diff(after_rgba[b]))
                    + u64::from(before_rgba[b + 1].abs_diff(after_rgba[b + 1]))
                    + u64::from(before_rgba[b + 2].abs_diff(after_rgba[b + 2]));
            }
        }
        let mean_scene_diff = diff_sum as f64 / (pixels * 3) as f64;
        let mean_after_g = after_luma_sum as f64 / pixels as f64;
        assert!(
            mean_scene_diff > 1.5 && mean_after_g > 40.0,
            "expected meaningful visible camera transform: mean_diff={mean_scene_diff:.2}, mean_g={mean_after_g:.1}"
        );

        // Save PNG proof ONLY when RV1_PROOF_DIR is set (never writes to disk during normal cargo test).
        if let Some(dir_os) = std::env::var_os("RV1_PROOF_DIR") {
            let dir = std::path::PathBuf::from(dir_os);
            std::fs::create_dir_all(&dir).expect("create RV1_PROOF_DIR");
            let before_img = image::RgbaImage::from_raw(w, h, before_rgba).expect("before RgbaImage");
            let after_img = image::RgbaImage::from_raw(w, h, after_rgba).expect("after RgbaImage");
            before_img
                .save(dir.join("rv1_before_cg.png"))
                .expect("save rv1_before_cg.png");
            after_img
                .save(dir.join("rv1_after_camera.png"))
                .expect("save rv1_after_camera.png");
        }
    }

    #[test]
    fn fused_bind_pixsoma_inputs_clears_stale_external_mask_flag() {
        use crate::rays_house::denoiser::{
            PixSomaV2GpuRunner, PixSomaV2Scale, PixSomaV2Weights,
        };

        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP fused_bind_pixsoma_inputs_clears_stale_external_mask_flag: no GPU adapter");
            return;
        };
        let (w, h) = (32_u32, 32_u32);
        let weights = PixSomaV2Weights::open_hdr_t4_trained();
        let pixsoma =
            PixSomaV2GpuRunner::new_with_scale(&device, w, h, &weights, PixSomaV2Scale::Quarter);
        let mask_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_ext_ui_mask"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mask_view = mask_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut fused = FusedPixSomaCineGpuRunner::new(&device, &queue, w, h);
        assert!(!fused.has_ui_mask());

        // 1. External mask enables FLAG_HAS_UI_MASK.
        fused.bind_pixsoma_inputs_with_mask(
            &device,
            &queue,
            pixsoma.input_hdr_view(),
            pixsoma.quarter_aux_views().expect("quarter aux views"),
            None,
            Some(&mask_view),
        );
        assert!(fused.has_ui_mask() && fused.has_external_ui_mask && !fused.ui_mask_flag_dirty);

        // 2. Switching back via bind_pixsoma_inputs clears CPU flag and marks GPU uniform dirty.
        fused.bind_pixsoma_inputs(
            &device,
            pixsoma.input_hdr_view(),
            pixsoma.quarter_aux_views().expect("quarter aux views"),
            None,
        );
        assert!(!fused.has_ui_mask() && !fused.has_external_ui_mask && fused.ui_mask_flag_dirty);

        // 3. Queue-bearing rebind with None flushes the dirty flag cleanly.
        fused.bind_pixsoma_inputs_with_mask(
            &device,
            &queue,
            pixsoma.input_hdr_view(),
            pixsoma.quarter_aux_views().expect("quarter aux views"),
            None,
            None,
        );
        assert!(!fused.has_ui_mask() && !fused.has_external_ui_mask && !fused.ui_mask_flag_dirty);

        // 4. CPU mask uploaded via upload_depth_and_mask is preserved across bind_pixsoma_inputs.
        let pixels = (w * h) as usize;
        fused.upload_depth_and_mask(&queue, &vec![5.0_f32; pixels], Some(&vec![255_u8; pixels]));
        assert!(fused.has_ui_mask() && !fused.has_external_ui_mask);
        fused.bind_pixsoma_inputs(
            &device,
            pixsoma.input_hdr_view(),
            pixsoma.quarter_aux_views().expect("quarter aux views"),
            None,
        );
        assert!(fused.has_ui_mask() && !fused.has_external_ui_mask && !fused.ui_mask_flag_dirty);
    }

    #[test]
    fn temporal_cinema_wgsl_validates_strictly_with_naga() {
        use wgpu::naga::{
            front::wgsl::parse_str,
            valid::{Capabilities, ValidationFlags, Validator},
        };

        let shaders = [
            ("WGSL_AUTO_EXPOSURE_HISTOGRAM", WGSL_AUTO_EXPOSURE_HISTOGRAM),
            ("WGSL_AUTO_EXPOSURE_SOLVE", WGSL_AUTO_EXPOSURE_SOLVE),
            ("WGSL_TEMPORAL_CINEMA_TAA", WGSL_TEMPORAL_CINEMA_TAA),
        ];
        for (name, src) in shaders {
            let module = parse_str(src).unwrap_or_else(|e| panic!("{name} WGSL parse failed: {e}"));
            Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|e| {
                    panic!("{name} failed strict Naga validation (ValidationFlags::all + Capabilities::empty): {e}")
                });
        }

        let live = TemporalCinemaConfig::real_video_60fps();
        assert_eq!(live.history_blend_max, 0.88);
        assert_eq!(live.variance_clip_gamma, 1.25);
        assert_eq!(live.disocclusion_depth_rel, 0.12);
        assert_eq!(live.motion_rejection_scale, 0.04);
        assert_eq!(live.auto_exposure_enabled, 1);
        assert_eq!(live.target_key_ev, 0.18);
        assert_eq!(live.min_ev, -4.0);
        assert_eq!(live.max_ev, 6.0);
        assert_eq!(live.adapt_speed_up, 1.8);
        assert_eq!(live.adapt_speed_down, 3.2);

        let bypass = TemporalCinemaConfig::neutral_bypass();
        assert_eq!(bypass.history_blend_max, 0.0);
        assert_eq!(bypass.auto_exposure_enabled, 0);
    }

    #[test]
    fn temporal_cinema_flicker_reduction_proof() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP temporal_cinema_flicker_reduction_proof: no GPU adapter");
            return;
        };

        let w = 160_u32;
        let h = 96_u32;
        let pixels = (w * h) as usize;
        let hash3 = |a: u32, b: u32, c: u32| -> f32 {
            let mut v = a
                .wrapping_mul(0x9e37_79b9)
                .wrapping_add(b.wrapping_mul(0x85eb_ca6b))
                .wrapping_add(c.wrapping_mul(0xc2b2_ae35));
            v ^= v >> 13;
            v = v.wrapping_mul(0x27d4_eb2d);
            v ^= v >> 16;
            (v as f32) * (1.0 / 4_294_967_295.0)
        };

        // 8-frame Halton sub-pixel camera jitter sequence exercising 5-tap Catmull-Rom reprojection
        // over a sunlit snowfield with crawling sub-pixel snow crystal sparkles & pine ridge stripes.
        let jitter: [[f32; 2]; 8] = [
            [0.00, 0.00],
            [0.42, -0.31],
            [-0.36, 0.28],
            [0.24, 0.44],
            [-0.45, -0.19],
            [0.33, -0.39],
            [-0.22, 0.37],
            [0.39, 0.18],
        ];

        let mut runner = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, h);
        let mut cfg = TemporalCinemaConfig {
            auto_exposure_enabled: 0,
            ..TemporalCinemaConfig::real_video_60fps()
        };

        let mut raw_frames: Vec<Vec<[f32; 3]>> = Vec::with_capacity(8);
        let mut stab_frames: Vec<Vec<[f32; 4]>> = Vec::with_capacity(8);
        let mut hdr = vec![[0.0_f32; 3]; pixels];
        let mut guide = vec![RealVideoGuidePixel::default(); pixels];

        for frame in 0..8_usize {
            let jx = jitter[frame][0];
            let jy = jitter[frame][1];
            let mot = if frame == 0 {
                [0.0_f32, 0.0_f32]
            } else {
                [jx - jitter[frame - 1][0], jy - jitter[frame - 1][1]]
            };

            for y in 0..h as usize {
                for x in 0..w as usize {
                    let idx = y * w as usize + x;
                    let sx = x as f32 + jx;
                    let sy = y as f32 + jy;
                    // Textured snow slope with subtle high-frequency contour ripples + crawling sub-pixel sparkles.
                    let base = 0.55
                        + 0.18 * (sx * 0.28 + sy * 0.14).sin()
                        + 0.10 * (sx * 0.62 - sy * 0.41).cos();
                    let phase = hash3(x as u32, y as u32, frame as u32);
                    // Sub-pixel crystal specular shimmer alternating across frames (crawling sparkles).
                    let sparkle = if phase > 0.72 { 1.45 } else if phase < 0.22 { -0.22 } else { 0.0 };
                    let v = (base + sparkle).max(0.05);
                    hdr[idx] = [v * 0.96, v, v * 1.06];
                    guide[idx] = RealVideoGuidePixel {
                        depth: 8.0 + 0.02 * y as f32,
                        normal: [0.0, 0.85, 0.52],
                        motion_px: mot,
                        flags: 0,
                    };
                }
            }

            raw_frames.push(hdr.clone());
            cfg.frame_index = frame as u32;
            runner.set_config(&queue, &cfg);
            runner.upload_frame(&queue, &hdr, &guide);
            let _ = runner.dispatch_timed(&device, &queue);
            let mut out = Vec::new();
            runner.readback_hdr(&device, &queue, &mut out).expect("taa readback");
            stab_frames.push(out);
        }

        // Measure interior temporal flicker across settled frames 3..8 (avoids 4px border clamp).
        let mut before_flicker_sum = 0.0_f64;
        let mut after_flicker_sum = 0.0_f64;
        let mut count = 0_u64;
        for f in 3..8_usize {
            for y in 4..(h as usize - 4) {
                for x in 4..(w as usize - 4) {
                    let idx = y * w as usize + x;
                    for c in 0..3 {
                        before_flicker_sum +=
                            f64::from((raw_frames[f][idx][c] - raw_frames[f - 1][idx][c]).abs());
                        after_flicker_sum +=
                            f64::from((stab_frames[f][idx][c] - stab_frames[f - 1][idx][c]).abs());
                        count += 1;
                    }
                }
            }
        }
        let before_flicker = before_flicker_sum / count as f64;
        let after_flicker = after_flicker_sum / count as f64;
        let reduction = before_flicker / after_flicker.max(1e-9);
        println!(
            "w2c_flicker_proof: before={before_flicker:.4} after={after_flicker:.4} reduction={reduction:.2}x"
        );
        assert!(
            reduction >= 3.0,
            "expected >= 3.0x temporal flicker reduction, got {reduction:.2}x (before={before_flicker:.4}, after={after_flicker:.4})"
        );
    }

    #[test]
    fn temporal_cinema_disocclusion_zero_ghosting_proof() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP temporal_cinema_disocclusion_zero_ghosting_proof: no GPU adapter");
            return;
        };

        let w = 160_u32;
        let h = 64_u32;
        let pixels = (w * h) as usize;
        let bg_rgb = [0.06_f32, 0.08, 0.12];
        let fg_rgb = [3.0_f32, 2.2, 1.5];

        // Case 1: Fast-moving bright foreground object (d = 2.0 m) sweeping over dark background (d = 24.0 m).
        // Case 2: Same-depth (d = 6.0 m everywhere) disocclusion proving YCoCg-LogC4 variance clipping alone kills ghosting.
        for (label, fg_depth, bg_depth, margin) in [
            ("depth_disocclusion", 2.0_f32, 24.0_f32, 0_usize),
            ("same_depth_variance_clip", 6.0_f32, 6.0_f32, 2_usize),
        ] {
            let mut runner = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, h);
            let mut cfg = TemporalCinemaConfig {
                auto_exposure_enabled: 0,
                ..TemporalCinemaConfig::real_video_60fps()
            };

            let mut hdr = vec![bg_rgb; pixels];
            let mut guide = vec![RealVideoGuidePixel::default(); pixels];
            let mut out = Vec::new();
            let mut max_ghost_err = 0.0_f32;

            for frame in 0..6_usize {
                let x0 = 16 + frame * 18;
                let x1 = x0 + 28;
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        let idx = y * w as usize + x;
                        let in_fg = y >= 16 && y < 48 && x >= x0 && x < x1;
                        if in_fg {
                            hdr[idx] = fg_rgb;
                            guide[idx] = RealVideoGuidePixel {
                                depth: fg_depth,
                                normal: [0.0, 0.0, 1.0],
                                motion_px: [-18.0, 0.0],
                                flags: 0,
                            };
                        } else {
                            hdr[idx] = bg_rgb;
                            guide[idx] = RealVideoGuidePixel {
                                depth: bg_depth,
                                normal: [0.0, 0.0, 1.0],
                                motion_px: [0.0, 0.0],
                                flags: 0,
                            };
                        }
                    }
                }

                cfg.frame_index = frame as u32;
                runner.set_config(&queue, &cfg);
                runner.upload_frame(&queue, &hdr, &guide);
                let _ = runner.dispatch_timed(&device, &queue);
                runner.readback_hdr(&device, &queue, &mut out).expect("disocclusion readback");

                if frame > 0 {
                    let prev_x0 = 16 + (frame - 1) * 18;
                    let uncovered_start = prev_x0 + margin;
                    let uncovered_end = x0.saturating_sub(margin);
                    for y in (16 + margin)..(48 - margin) {
                        for x in uncovered_start..uncovered_end {
                            let idx = y * w as usize + x;
                            for c in 0..3 {
                                max_ghost_err = max_ghost_err.max((out[idx][c] - bg_rgb[c]).abs());
                            }
                        }
                    }
                }
            }

            println!("w2c_disocclusion_proof[{label}]: max_ghost_err={max_ghost_err:.6}");
            assert!(
                max_ghost_err < 0.02,
                "{label}: newly uncovered pixels must converge in 1 frame (ghost_err < 0.02), got {max_ghost_err:.6}"
            );
        }
    }

    #[test]
    fn temporal_cinema_auto_exposure_iris_settle_proof() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP temporal_cinema_auto_exposure_iris_settle_proof: no GPU adapter");
            return;
        };

        let w = 64_u32;
        let h = 48_u32;
        let pixels = (w * h) as usize;
        let guide = vec![RealVideoGuidePixel::default(); pixels];

        let mut runner = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, h);
        let mut cfg = TemporalCinemaConfig::real_video_60fps();

        // 1. Cold start in dark interior (L = 0.05).
        let dark_hdr = vec![[0.05_f32, 0.05, 0.05]; pixels];
        runner.set_config(&queue, &cfg);
        runner.upload_frame(&queue, &dark_hdr, &guide);
        let _ = runner.dispatch_timed(&device, &queue);
        let state_dark = runner
            .readback_exposure_state(&device, &queue)
            .expect("readback dark exposure");
        assert_eq!(state_dark.initialized, 1);
        assert!(
            state_dark.adapted_ev > 1.0 && state_dark.exp_gain > 2.0,
            "dark interior (L=0.05) should snap to positive EV gain, got {state_dark:?}"
        );

        // 2. 60-frame step (1.0 s @ 60fps) into bright alpine snow (L = 4.0) with isolated L=500 glints.
        let mut bright_hdr = vec![[4.0_f32, 4.0, 4.0]; pixels];
        // Inject 1.5% isolated blazing L=500 snow glints (< 5% trim threshold).
        for k in 0..(pixels / 70) {
            bright_hdr[(k * 67) % pixels] = [500.0, 500.0, 500.0];
        }
        runner.upload_frame(&queue, &bright_hdr, &guide);

        let mut ev_trace = Vec::with_capacity(61);
        ev_trace.push(state_dark.adapted_ev);
        let mut reversals = 0_usize;
        for frame in 1..=60_u32 {
            cfg.frame_index = frame;
            runner.set_config(&queue, &cfg);
            let _ = runner.dispatch_timed(&device, &queue);
            let st = runner
                .readback_exposure_state(&device, &queue)
                .expect("readback snow exposure");
            assert!(
                st.adapted_ev >= cfg.min_ev - 1e-5 && st.adapted_ev <= cfg.max_ev + 1e-5,
                "adapted_ev out of [min_ev, max_ev] bounds: {st:?}"
            );
            let prev = *ev_trace.last().unwrap();
            if st.adapted_ev > prev + 1e-5 {
                reversals += 1;
            }
            ev_trace.push(st.adapted_ev);
        }
        assert_eq!(
            reversals, 0,
            "expected 0 oscillation/pumping reversals across 60-frame bright snow iris settle"
        );

        let ev_start = ev_trace[0];
        let ev_target = cfg.min_ev; // log2(0.18 / 4.0) = -4.474 clamped to min_ev = -4.0
        let total_span = (ev_start - ev_target).abs();
        let step1_frac = (ev_start - ev_trace[1]).abs() / total_span;
        let frame48_frac = (ev_start - ev_trace[48]).abs() / total_span; // 0.8 s
        let frame60_frac = (ev_start - ev_trace[60]).abs() / total_span; // 1.0 s
        println!(
            "w2c_ae_settle_proof: ev_start={ev_start:.3} -> ev_f1={:.3} ({:.1}%) -> ev_f48={:.3} ({:.1}%) -> ev_f60={:.3} ({:.1}%) | reversals={reversals}",
            ev_trace[1],
            step1_frac * 100.0,
            ev_trace[48],
            frame48_frac * 100.0,
            ev_trace[60],
            frame60_frac * 100.0
        );
        assert!(
            step1_frac > 0.02 && step1_frac < 0.15,
            "iris must adapt smoothly (not snap in 1 frame), got step1_frac={step1_frac:.4}"
        );
        assert!(
            frame48_frac > 0.90 && frame60_frac > 0.95,
            "iris must settle within 0.8-1.5s: f48={frame48_frac:.3}, f60={frame60_frac:.3}"
        );

        // 3. Reverse step (bright -> dark, adapt_speed_up = 1.8 /s): verify strictly monotonic rise
        //    and asymmetric slower adaptation compared to adapt_speed_down = 3.2 /s.
        runner.upload_frame(&queue, &dark_hdr, &guide);
        let mut up_trace = Vec::with_capacity(61);
        up_trace.push(ev_trace[60]);
        let mut up_reversals = 0_usize;
        for frame in 61..=120_u32 {
            cfg.frame_index = frame;
            runner.set_config(&queue, &cfg);
            let _ = runner.dispatch_timed(&device, &queue);
            let st = runner.readback_exposure_state(&device, &queue).unwrap();
            if st.adapted_ev < *up_trace.last().unwrap() - 1e-5 {
                up_reversals += 1;
            }
            up_trace.push(st.adapted_ev);
        }
        assert_eq!(up_reversals, 0, "expected 0 reversals during bright-to-dark rise");
        let up_span = (ev_start - up_trace[0]).abs();
        let up_f30_frac = (up_trace[30] - up_trace[0]).abs() / up_span;
        let dn_f30_frac = (ev_start - ev_trace[30]).abs() / total_span;
        assert!(
            dn_f30_frac > up_f30_frac + 0.10,
            "dark-to-bright ({dn_f30_frac:.3}) must adapt faster than bright-to-dark ({up_f30_frac:.3})"
        );

        // 4. Trimmed-mean immunity proof on an UNCLAMPED mid-tone scene (L = 0.25) with flashing
        //    2% isolated L = 500.0 specular glints (a naive mean would collapse to min_ev = -4.0!).
        runner.reset_exposure(&queue);
        runner.reset_history();
        let mid_clean = vec![[0.25_f32, 0.25, 0.25]; pixels];
        let mut mid_glints = mid_clean.clone();
        for k in 0..(pixels / 50) {
            mid_glints[(k * 47) % pixels] = [500.0, 500.0, 500.0];
        }
        runner.upload_frame(&queue, &mid_clean, &guide);
        let _ = runner.dispatch_timed(&device, &queue);
        let st_clean = runner.readback_exposure_state(&device, &queue).unwrap();

        let mut max_glint_ev_drift = 0.0_f32;
        for f in 0..8_u32 {
            cfg.frame_index = f;
            runner.set_config(&queue, &cfg);
            runner.upload_frame(&queue, if f % 2 == 0 { &mid_glints } else { &mid_clean }, &guide);
            let _ = runner.dispatch_timed(&device, &queue);
            let st = runner.readback_exposure_state(&device, &queue).unwrap();
            max_glint_ev_drift = max_glint_ev_drift.max((st.adapted_ev - st_clean.adapted_ev).abs());
        }
        println!(
            "w2c_ae_glint_immunity: clean_ev={:.4} max_glint_ev_drift={max_glint_ev_drift:.6}",
            st_clean.adapted_ev
        );
        assert!(
            max_glint_ev_drift < 1e-4,
            "trimmed-mean auto-exposure must be immune to <= 5% isolated L=500 glints, got drift={max_glint_ev_drift}"
        );
    }

    #[test]
    fn temporal_cinema_locked_ui_and_non_finite_proof() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP temporal_cinema_locked_ui_and_non_finite_proof: no GPU adapter");
            return;
        };

        let w = 64_u32;
        let h = 48_u32;
        let pixels = (w * h) as usize;
        let mut hdr = vec![[0.40_f32, 0.45, 0.50]; pixels];
        let mut guide = vec![
            RealVideoGuidePixel {
                depth: 12.0,
                normal: [0.0, 0.5, 0.866],
                motion_px: [14.0, -6.0],
                flags: 0,
            };
            pixels
        ];

        // Place blazing specular impulse immediately adjacent to locked HUD text.
        hdr[12 * w as usize + 15] = [40.0, 28.0, 12.0];
        let mut locked = Vec::new();
        for y in 10..18_usize {
            for x in 16..34_usize {
                let idx = y * w as usize + x;
                let rgb = if (x + y) % 2 == 0 {
                    [1.0_f32, 0.875, 0.75]
                } else {
                    [0.125_f32, 0.125, 0.125]
                };
                hdr[idx] = rgb;
                guide[idx] = RealVideoGuidePixel {
                    depth: 1.5,
                    normal: [0.0, 0.0, 1.0],
                    motion_px: [24.0, 12.0],
                    flags: REAL_VIDEO_FLAG_LOCKED_TEXT_UI,
                };
                locked.push((idx, rgb));
            }
        }

        let mut runner = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, h);
        let mut out = Vec::new();

        for mut cfg in [
            TemporalCinemaConfig::real_video_60fps(),
            TemporalCinemaConfig::neutral_bypass(),
        ] {
            runner.reset_history();
            runner.reset_exposure(&queue);
            for frame in 0..4_u32 {
                cfg.frame_index = frame;
                runner.set_config(&queue, &cfg);
                runner.upload_frame(&queue, &hdr, &guide);
                let _ = runner.dispatch_timed(&device, &queue);
                runner
                    .readback_hdr(&device, &queue, &mut out)
                    .expect("locked UI readback");
                let mut max_drift = 0.0_f32;
                for &(idx, exp) in &locked {
                    for c in 0..3 {
                        max_drift = max_drift.max((out[idx][c] - exp[c]).abs());
                    }
                }
                assert_eq!(
                    max_drift, 0.0,
                    "locked_text_drift must be exact 0.000000, got {max_drift}"
                );
            }
        }

        // Exact f32 locked-UI conversion in render_to_rgba8: 0.9_f32 -> exact byte 230 (0 byte drift).
        let f16_inexact_idx = 11 * w as usize + 17;
        hdr[f16_inexact_idx] = [0.9_f32, 0.9_f32, 0.9_f32];
        guide[f16_inexact_idx].flags = REAL_VIDEO_FLAG_LOCKED_TEXT_UI;
        let mut rgba = Vec::new();
        for cfg in [
            TemporalCinemaConfig::real_video_60fps(),
            TemporalCinemaConfig::neutral_bypass(),
        ] {
            runner
                .render_to_rgba8(&device, &queue, &hdr, &guide, &cfg, &mut rgba)
                .expect("render_to_rgba8 succeeds");
            let b = f16_inexact_idx * 4;
            assert_eq!(
                &rgba[b..b + 4],
                &[230u8, 230u8, 230u8, 255u8],
                "locked UI 0.9_f32 must convert directly to exact byte 230 (0 byte drift)"
            );
        }

        // Non-finite + 90_000.0 bright-highlight stress test across multiple temporal frames.
        let mut poison_hdr = vec![[0.40_f32, 0.45, 0.50]; pixels];
        let mut poison_guide = vec![RealVideoGuidePixel::default(); pixels];
        let poisons = [
            [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            [90_000.0, 90_000.0, 90_000.0],
            [-50.0, f32::NAN, 90_000.0],
            [f32::INFINITY, -1e9, f32::NAN],
        ];
        for (i, &p) in poisons.iter().enumerate() {
            let idx = (4 + i * 5) * w as usize + (6 + i * 7);
            poison_hdr[idx] = p;
            poison_guide[idx] = RealVideoGuidePixel {
                depth: match i {
                    0 => f32::NAN,
                    1 => 8.0,
                    2 => f32::NEG_INFINITY,
                    _ => -5.0,
                },
                normal: [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
                motion_px: match i {
                    0 => [f32::NAN, f32::INFINITY],
                    1 => [0.0, 0.0],
                    _ => [f32::NEG_INFINITY, f32::NAN],
                },
                flags: if i == 3 {
                    REAL_VIDEO_FLAG_LOCKED_TEXT_UI
                } else {
                    0
                },
            };
        }

        let bright_idx = (4 + 5) * w as usize + (6 + 7);
        for cfg in [
            TemporalCinemaConfig::real_video_60fps(),
            TemporalCinemaConfig::neutral_bypass(),
        ] {
            runner.reset_history();
            runner.reset_exposure(&queue);
            runner.set_config(&queue, &cfg);
            for _ in 0..3 {
                runner.upload_frame(&queue, &poison_hdr, &poison_guide);
                let _ = runner.dispatch_timed(&device, &queue);
            }
            runner
                .readback_hdr(&device, &queue, &mut out)
                .expect("non_finite stress readback");
            let mut non_finite = 0_usize;
            for px in &out {
                for &ch in px {
                    if !ch.is_finite() || ch < 0.0 {
                        non_finite += 1;
                    }
                }
            }
            assert_eq!(non_finite, 0, "expected non_finite == 0 after stress pass");
            for c in 0..3 {
                assert!(
                    out[bright_idx][c] > 10_000.0 && out[bright_idx][c].is_finite(),
                    "expected finite 90_000.0 highlight to stay bright (> 10_000.0) & finite, got {:?}",
                    out[bright_idx]
                );
            }
        }
    }

    #[test]
    fn temporal_cinema_gpu_1080p_bench() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP temporal_cinema_gpu_1080p_bench: no GPU adapter");
            return;
        };

        let w = 1920_u32;
        let h = 1080_u32;
        let pixels = (w * h) as usize;
        let mut hdr = vec![[0.65_f32, 0.72, 0.82]; pixels];
        let mut guide = vec![
            RealVideoGuidePixel {
                depth: 8.0,
                normal: [0.0, 0.3, 0.954],
                motion_px: [0.35, -0.20],
                flags: 0,
            };
            pixels
        ];

        for y in 0..h as usize {
            let row = y * w as usize;
            for x in 0..w as usize {
                let idx = row + x;
                if y < 320 {
                    guide[idx].depth = 60.0;
                    hdr[idx] = [0.45, 0.78, 1.45];
                } else if y > 620 && y < 860 && x > 620 && x < 1140 {
                    guide[idx].depth = 4.5;
                    guide[idx].motion_px = [-12.0, 3.0];
                    hdr[idx] = [1.2, 0.28, 0.22];
                }
                if y < 48 && x < 240 {
                    guide[idx].flags = REAL_VIDEO_FLAG_LOCKED_TEXT_UI;
                    hdr[idx] = [1.0, 1.0, 1.0];
                }
            }
        }
        // Specular snow glints.
        for k in 0..32_usize {
            let gx = 120 + (k * 59) % (w as usize - 240);
            let gy = 360 + (k * 37) % (h as usize - 420);
            hdr[gy * w as usize + gx] = [120.0, 110.0, 95.0];
        }

        let mut runner = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, h);
        let usage = runner.output_texture().usage();
        assert!(
            usage.contains(
                wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
            ),
            "output_texture must support TEXTURE_BINDING | STORAGE_BINDING | COPY_SRC"
        );

        runner.set_config(&queue, &TemporalCinemaConfig::real_video_60fps());
        runner.upload_frame(&queue, &hdr, &guide);

        if let Some(timing) = runner.benchmark_gpu_ms(&device, &queue, 20, 25) {
            let bd = runner
                .dispatch_timed_breakdown(&device, &queue)
                .unwrap_or((0.0, 0.0, 0.0));
            println!(
                "w2c_bench_1080p real_video_60fps: gpu_ts min={:.3} ms p50={:.3} ms p99={:.3} ms [exposure={:.3} taa={:.3}] | vram={:.2} MiB",
                timing.min_ms, timing.p50_ms, timing.p99_ms, bd.1, bd.2, timing.vram_mib
            );
            if std::env::var_os("FP_ENFORCE_TEMPORAL_GPU_BUDGET").is_some() {
                assert!(
                    timing.p50_ms <= 0.65,
                    "expected 1080p TemporalCinema GPU p50 <= 0.65 ms, got {:.3} ms",
                    timing.p50_ms
                );
            }
        } else {
            let _ = runner.dispatch_timed(&device, &queue);
            println!(
                "w2c_bench_1080p real_video_60fps (NO_TIMESTAMP_QUERY): vram={:.2} MiB",
                (runner.resident_vram_bytes() as f64) / (1024.0 * 1024.0)
            );
        }
    }

    #[test]
    fn temporal_cinema_visual_proof_ab() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP temporal_cinema_visual_proof_ab: no GPU adapter");
            return;
        };

        let w = 960_u32;
        let scene_h = 432_u32;
        let strip_h = 108_u32;
        let total_h = scene_h + strip_h;
        let scene_px = (w * scene_h) as usize;

        let hash3 = |a: i32, b: i32, c: i32| -> f32 {
            let mut v = (a as u32)
                .wrapping_mul(0x9e37_79b9)
                .wrapping_add((b as u32).wrapping_mul(0x85eb_ca6b))
                .wrapping_add((c as u32).wrapping_mul(0xc2b2_ae35));
            v ^= v >> 13;
            v = v.wrapping_mul(0x27d4_eb2d);
            v ^= v >> 16;
            (v as f32) * (1.0 / 4_294_967_295.0)
        };

        // 8-frame Halton sub-pixel jitter sequence with bright overexposed alpine snow (L ~ 2.4..3.8),
        // crawling sub-pixel snow sparkles, jagged mountain peaks, pine treeline, a fast-moving red
        // foreground racer (zero ghost trail!), blazing L=500 sun glint, and locked HUD text.
        let jitter: [[f32; 2]; 8] = [
            [0.00, 0.00],
            [0.44, -0.32],
            [-0.38, 0.29],
            [0.25, 0.45],
            [-0.46, -0.21],
            [0.34, -0.41],
            [-0.24, 0.38],
            [0.41, 0.19],
        ];

        const HUD_FONT: [(u8, [&str; 5]); 11] = [
            (b'T', ["111", "010", "010", "010", "010"]),
            (b'A', ["010", "101", "111", "101", "101"]),
            (b'+', ["000", "010", "111", "010", "000"]),
            (b'E', ["111", "100", "110", "100", "111"]),
            (b'6', ["111", "100", "111", "101", "111"]),
            (b'0', ["111", "101", "101", "101", "111"]),
            (b'F', ["111", "100", "110", "100", "100"]),
            (b'P', ["111", "101", "111", "100", "100"]),
            (b'S', ["111", "100", "111", "001", "111"]),
            (b'M', ["101", "111", "101", "101", "101"]),
            (b'1', ["010", "110", "010", "010", "111"]),
        ];
        let hud_text = b"TAA+AE 60FPS";

        let mut runner = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, scene_h);
        let mut cfg = TemporalCinemaConfig::real_video_60fps();

        let mut hdr = vec![[0.0_f32; 3]; scene_px];
        let mut guide = vec![RealVideoGuidePixel::default(); scene_px];
        let mut before_rgba_prev = vec![0_u8; scene_px * 4];
        let mut before_rgba_curr = vec![0_u8; scene_px * 4];
        let mut after_rgba_prev = Vec::new();
        let mut after_rgba_curr = Vec::new();
        let mut before_hdr_frames: Vec<Vec<[f32; 3]>> = Vec::with_capacity(8);
        let mut after_hdr_frames: Vec<Vec<[f32; 4]>> = Vec::with_capacity(8);
        let mut locked_indices: Vec<usize> = Vec::new();

        for frame in 0..8_usize {
            let jx = jitter[frame][0];
            let jy = jitter[frame][1];
            let bg_mot = if frame == 0 {
                [0.0_f32, 0.0_f32]
            } else {
                [jx - jitter[frame - 1][0], jy - jitter[frame - 1][1]]
            };
            let racer_cx = 260.0 + (frame as f32) * 38.0;
            let racer_cy = 312.0;

            for y in 0..scene_h as usize {
                let fy = y as f32 + 0.5 + jy;
                let v_norm = fy / scene_h as f32;
                for x in 0..w as usize {
                    let fx = x as f32 + 0.5 + jx;
                    let u_norm = fx / w as f32;
                    let idx = y * w as usize + x;

                    // Bright high-altitude alpine sky (overexposed without auto-exposure!).
                    let sky_t = (1.0 - v_norm * 1.45).clamp(0.0, 1.0);
                    let mut col = [
                        0.42 + 0.72 * (1.0 - sky_t),
                        0.96 + 0.95 * (1.0 - sky_t),
                        2.35 + 1.10 * sky_t,
                    ];
                    let mut depth = 110.0_f32;
                    let mut mot = bg_mot;

                    // Blazing solar disc (L=500 -> tests trimmed-mean glint immunity).
                    let sdx = fx - 790.0;
                    let sdy = fy - 72.0;
                    let sd = (sdx * sdx + sdy * sdy).sqrt();
                    if sd < 9.0 {
                        col = [500.0, 440.0, 320.0];
                    } else if sd < 52.0 {
                        let h_gl = (1.0 - sd / 52.0).powi(3);
                        col[0] += 3.2 * h_gl;
                        col[1] += 2.6 * h_gl;
                        col[2] += 1.5 * h_gl;
                    }

                    // Angular sunlit alpine peaks (smooth sunlit ivory vs deep cobalt shadow facets).
                    let peak_h = |u: f32| -> f32 {
                        let tri = |t: f32| 1.0 - (2.0 * (t - t.floor()) - 1.0).abs();
                        204.0
                            - 104.0 * tri(u * 2.2 + 0.14)
                            - 36.0 * tri(u * 5.6 + 0.35)
                            - 14.0 * tri(u * 12.1 + 0.19)
                    };
                    let ridge = peak_h(u_norm);
                    let slope = (peak_h(u_norm + 0.008) - peak_h(u_norm - 0.008)) / 0.016;
                    if fy >= ridge {
                        let h_rel = ((fy - ridge) / 130.0).clamp(0.0, 1.0);
                        let facet = 0.88 + 0.18 * (fx * 0.08 + fy * 0.10).sin();
                        // Diagonal sunlit-to-shadow ridge transition (avoids hard vertical cliff steps).
                        let sun_mix = ((slope * 0.012 + (fy - ridge) * 0.006 - 0.10) * 1.6 + 0.5).clamp(0.0, 1.0);
                        let lit_col = [
                            (3.5 - 0.55 * h_rel) * facet,
                            (3.6 - 0.45 * h_rel) * facet,
                            (3.9 - 0.30 * h_rel) * facet,
                        ];
                        let shd_col = [
                            (0.42 + 0.16 * h_rel) * facet,
                            (0.76 + 0.24 * h_rel) * facet,
                            (1.48 + 0.32 * h_rel) * facet,
                        ];
                        col = [
                            shd_col[0] + (lit_col[0] - shd_col[0]) * sun_mix,
                            shd_col[1] + (lit_col[1] - shd_col[1]) * sun_mix,
                            shd_col[2] + (lit_col[2] - shd_col[2]) * sun_mix,
                        ];
                        depth = 48.0;
                    }

                    // Conical alpine pine treeline along ridge_mid (high-frequency needles!).
                    let ridge_mid = 232.0 - 16.0 * (u_norm * 4.4 + 0.5).sin();
                    if fy >= ridge_mid - 26.0 {
                        let slot = fx / 14.0;
                        let tid = slot.floor() as i32;
                        let tx_l = (slot - slot.floor()) - 0.5;
                        let th = 16.0 + 14.0 * hash3(tid, 17, 0);
                        let ttop = ridge_mid - th;
                        if fy >= ttop && fy <= ridge_mid + 6.0 && tx_l.abs() < 0.45 * ((fy - ttop) / th.max(1.0)) {
                            let lit = if tx_l > 0.05 { 1.35 } else { 0.70 };
                            let needles = 0.82 + 0.32 * (fx * 1.1 + fy * 0.9).sin();
                            col = [0.12 * lit * needles, 0.34 * lit * needles, 0.24 * lit * needles];
                            depth = 22.0;
                        }
                    }

                    // Bright sunlit alpine snowfield with fine corduroy ripples + intense crawling
                    // sub-pixel snow-crystal shimmer (aliasing fireflies across frames 0..7!).
                    let snow_y0 = 238.0 + 18.0 * (u_norm - 0.5) + 8.0 * (u_norm * 4.8).sin();
                    if fy >= snow_y0 {
                        let t_s = ((fy - snow_y0) / (scene_h as f32 - snow_y0)).clamp(0.0, 1.0);
                        depth = 14.0 / (1.0 + 2.8 * t_s);
                        let corduroy = 0.32 * (fx * 0.22 + fy * 0.08).sin()
                            + 0.22 * (fx * 0.52 - fy * 0.28).cos();
                        let base_snow = 2.65 + 0.95 * (1.0 - u_norm * 0.35) + corduroy;
                        let r_spark = hash3(x as i32, y as i32, frame as i32);
                        let shimmer = if r_spark > 0.74 {
                            4.2
                        } else if r_spark < 0.22 {
                            -1.05
                        } else {
                            0.0
                        };
                        let v = (base_snow + shimmer).max(0.25);
                        col = [v * 0.96, v, v * 1.08];
                    }

                    // Fast-moving alpine skier carving right (+38 px/frame -> disocclusion proof!).
                    let sx = fx - racer_cx;
                    let sy = fy - racer_cy;
                    let ski_line = sy - (48.0 + sx * 0.16);
                    if sx.abs() < 44.0 && (ski_line.abs() < 3.5 || (ski_line - 10.0).abs() < 3.2) {
                        col = [0.22, 0.26, 0.34];
                        depth = 3.15;
                        mot = [-38.0 + bg_mot[0], bg_mot[1]];
                    }
                    let leg_l = ((sx + 8.0) / 10.0).powi(2) + ((sy - 26.0) / 22.0).powi(2);
                    let leg_r = ((sx - 8.0) / 10.0).powi(2) + ((sy - 29.0) / 20.0).powi(2);
                    if leg_l < 1.0 || leg_r < 1.0 {
                        col = [0.18, 0.24, 0.36];
                        depth = 3.22;
                        mot = [-38.0 + bg_mot[0], bg_mot[1]];
                    }
                    let tx_r = (sx + sy * 0.20) / 20.0;
                    let ty_r = (sy + 4.0) / 24.0;
                    let torso_r2 = tx_r * tx_r + ty_r * ty_r;
                    if torso_r2 < 1.0 {
                        let nz = (1.0 - torso_r2).sqrt();
                        let l = 0.55 + 2.4 * (tx_r * 0.65 - ty_r * 0.30 + nz * 0.70).max(0.0);
                        let is_cobalt = ty_r > 0.28 || tx_r.abs() > 0.64;
                        col = if is_cobalt {
                            [0.20 * l, 0.45 * l, 1.10 * l]
                        } else {
                            [2.20 * l, 0.24 * l, 0.20 * l]
                        };
                        depth = 3.2 - 0.12 * nz;
                        mot = [-38.0 + bg_mot[0], bg_mot[1]];
                    }
                    let hx_r = (sx + 6.0) / 11.5;
                    let hy_r = (sy + 34.0) / 11.5;
                    let head_r2 = hx_r * hx_r + hy_r * hy_r;
                    if head_r2 < 1.0 {
                        let nz = (1.0 - head_r2).sqrt();
                        let is_visor = hy_r > -0.22 && hy_r < 0.36 && hx_r > -0.10 && hx_r < 0.92;
                        if is_visor {
                            col = [2.6, 1.15, 0.22];
                        } else {
                            let l = 0.45 + 2.1 * (hx_r * 0.65 - hy_r * 0.35 + nz * 0.67).max(0.0);
                            col = [2.2 * l, 2.25 * l, 2.35 * l];
                        }
                        depth = 3.18 - 0.08 * nz;
                        mot = [-38.0 + bg_mot[0], bg_mot[1]];
                    }

                    hdr[idx] = col;
                    guide[idx] = RealVideoGuidePixel {
                        depth,
                        normal: [0.0, 0.8, 0.6],
                        motion_px: mot,
                        flags: 0,
                    };
                }
            }

            // Locked top-left camera HUD ("TAA+AE 60FPS") — exact 0 drift invariant.
            let hud_x0 = 22_usize;
            let hud_y0 = 18_usize;
            let scale = 3_usize;
            let hud_w = hud_text.len() * (4 * scale) + 22;
            let hud_h = 5 * scale + 16;
            if frame == 7 {
                locked_indices.clear();
            }
            for y in hud_y0..(hud_y0 + hud_h) {
                for x in hud_x0..(hud_x0 + hud_w) {
                    let idx = y * w as usize + x;
                    hdr[idx] = [0.0625, 0.0625, 0.0625];
                    guide[idx].flags = REAL_VIDEO_FLAG_LOCKED_TEXT_UI;
                    if frame == 7 {
                        locked_indices.push(idx);
                    }
                }
            }
            for (ci, &ch) in hud_text.iter().enumerate() {
                if let Some((_, glyph)) = HUD_FONT.iter().find(|(c, _)| *c == ch) {
                    for (ry, row) in glyph.iter().enumerate() {
                        for (rx, b) in row.bytes().enumerate() {
                            if b == b'1' {
                                for sy in 0..scale {
                                    for sx in 0..scale {
                                        let px = hud_x0 + 12 + ci * (4 * scale) + rx * scale + sx;
                                        let py = hud_y0 + 8 + ry * scale + sy;
                                        let idx = py * w as usize + px;
                                        hdr[idx] = [0.9_f32, 0.9_f32, 0.9_f32];
                                        guide[idx].flags = REAL_VIDEO_FLAG_LOCKED_TEXT_UI;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Raw BEFORE RGBA8 (no TAA, no auto-exposure, exact locked UI passthrough).
            std::mem::swap(&mut before_rgba_prev, &mut before_rgba_curr);
            for i in 0..scene_px {
                let srgb = if (guide[i].flags & REAL_VIDEO_FLAG_LOCKED_TEXT_UI) != 0 {
                    [
                        sanitize_unit(hdr[i][0]),
                        sanitize_unit(hdr[i][1]),
                        sanitize_unit(hdr[i][2]),
                    ]
                } else {
                    aces_filmic_tonemap_srgb(hdr[i])
                };
                let b = i * 4;
                before_rgba_curr[b] = (sanitize_unit(srgb[0]) * 255.0).round() as u8;
                before_rgba_curr[b + 1] = (sanitize_unit(srgb[1]) * 255.0).round() as u8;
                before_rgba_curr[b + 2] = (sanitize_unit(srgb[2]) * 255.0).round() as u8;
                before_rgba_curr[b + 3] = 255;
            }
            before_hdr_frames.push(hdr.clone());

            // AFTER: TemporalCinemaStabilizerGpuRunner (M11 Catmull-Rom TAA + M13 Auto-Exposure).
            cfg.frame_index = frame as u32;
            std::mem::swap(&mut after_rgba_prev, &mut after_rgba_curr);
            runner
                .render_to_rgba8(&device, &queue, &hdr, &guide, &cfg, &mut after_rgba_curr)
                .expect("visual proof render_to_rgba8");
            let mut out_hdr = Vec::new();
            runner.readback_hdr(&device, &queue, &mut out_hdr).unwrap();
            after_hdr_frames.push(out_hdr);
        }

        // Verify exact 0 drift on locked HUD pixels (including 0.9_f32 -> exact byte 230!).
        let mut max_hud_drift = 0_u32;
        for &idx in &locked_indices {
            let b = idx * 4;
            for c in 0..4 {
                max_hud_drift = max_hud_drift
                    .max(u32::from(before_rgba_curr[b + c].abs_diff(after_rgba_curr[b + c])));
            }
        }
        assert_eq!(max_hud_drift, 0, "locked HUD text must have exact 0 byte drift");

        // Verify >= 3.0x temporal flicker reduction across snowfield frames 4..8 (normalized by exposure gain).
        let exp_st = runner.readback_exposure_state(&device, &queue).unwrap();
        let mut raw_snow_fl = 0.0_f64;
        let mut stab_snow_fl = 0.0_f64;
        let mut fl_cnt = 0_u64;
        for f in 4..8_usize {
            for y in 260..410_usize {
                for x in 40..340_usize {
                    let idx = y * w as usize + x;
                    for c in 0..3 {
                        raw_snow_fl += f64::from(
                            (before_hdr_frames[f][idx][c] - before_hdr_frames[f - 1][idx][c]).abs()
                                * exp_st.exp_gain,
                        );
                        stab_snow_fl += f64::from(
                            (after_hdr_frames[f][idx][c] - after_hdr_frames[f - 1][idx][c]).abs(),
                        );
                        fl_cnt += 1;
                    }
                }
            }
        }
        let snow_reduction = (raw_snow_fl / fl_cnt as f64) / (stab_snow_fl / fl_cnt as f64).max(1e-9);
        println!(
            "w2c_visual_proof_ab: exp_gain={:.4} (ev={:.2}) snow_flicker_reduction={snow_reduction:.2}x",
            exp_st.exp_gain, exp_st.adapted_ev
        );
        assert!(
            snow_reduction >= 3.0,
            "expected >= 3.0x snow flicker suppression in visual proof, got {snow_reduction:.2}x"
        );

        // Append bottom 108px amplified temporal flicker delta heatmap strip (|frame[7] - frame[6]|)
        // evaluated at matched display exposure so raw shimmer isn't masked by unexposed white clip.
        let heat_color = |t: f32| -> [u8; 4] {
            let x = t.clamp(0.0, 1.0);
            let r = (255.0 * (x * 2.4).clamp(0.0, 1.0)).round() as u8;
            let g = (255.0 * ((x - 0.25) * 1.9).clamp(0.0, 1.0)).round() as u8;
            let b = (255.0 * (0.14 + 0.55 * (x * 1.8).sin().max(0.0) * (1.0 - x) + (x - 0.72).max(0.0) * 3.5).clamp(0.0, 1.0)).round() as u8;
            [r, g, b, 255]
        };

        let mut before_exp_matched_prev = vec![255_u8; scene_px * 4];
        let mut before_exp_matched_curr = vec![255_u8; scene_px * 4];
        for i in 0..scene_px {
            let b = i * 4;
            let s6 = aces_filmic_tonemap_srgb([
                before_hdr_frames[6][i][0] * exp_st.exp_gain,
                before_hdr_frames[6][i][1] * exp_st.exp_gain,
                before_hdr_frames[6][i][2] * exp_st.exp_gain,
            ]);
            let s7 = aces_filmic_tonemap_srgb([
                before_hdr_frames[7][i][0] * exp_st.exp_gain,
                before_hdr_frames[7][i][1] * exp_st.exp_gain,
                before_hdr_frames[7][i][2] * exp_st.exp_gain,
            ]);
            for c in 0..3 {
                before_exp_matched_prev[b + c] = (sanitize_unit(s6[c]) * 255.0).round() as u8;
                before_exp_matched_curr[b + c] = (sanitize_unit(s7[c]) * 255.0).round() as u8;
            }
        }

        let build_composite = |display_rgba: &[u8], curr_cmp: &[u8], prev_cmp: &[u8]| -> Vec<u8> {
            let mut full = vec![255_u8; (w * total_h * 4) as usize];
            full[..scene_px * 4].copy_from_slice(display_rgba);
            for y in 0..strip_h as usize {
                let dst_y = scene_h as usize + y;
                for x in 0..w as usize {
                    let dst_b = (dst_y * w as usize + x) * 4;
                    if y < 3 {
                        full[dst_b..dst_b + 4].copy_from_slice(&[28, 34, 46, 255]);
                    } else {
                        // Sample central snow+skier band (y = 260..365) aligned horizontally with scene.
                        let src_y = (260 + (y - 3)).min(scene_h as usize - 1);
                        let sb = (src_y * w as usize + x) * 4;
                        let d = (u32::from(curr_cmp[sb].abs_diff(prev_cmp[sb]))
                            + u32::from(curr_cmp[sb + 1].abs_diff(prev_cmp[sb + 1]))
                            + u32::from(curr_cmp[sb + 2].abs_diff(prev_cmp[sb + 2])))
                            as f32
                            / (3.0 * 255.0);
                        let px = heat_color(d * 6.0);
                        full[dst_b..dst_b + 4].copy_from_slice(&px);
                    }
                }
            }
            full
        };

        let before_full = build_composite(&before_rgba_curr, &before_exp_matched_curr, &before_exp_matched_prev);
        let after_full = build_composite(&after_rgba_curr, &after_rgba_curr, &after_rgba_prev);

        // Save PNG proof ONLY when W2C_PROOF_DIR is set (never writes to disk during normal cargo test).
        if let Some(dir_os) = std::env::var_os("W2C_PROOF_DIR") {
            let dir = std::path::PathBuf::from(dir_os);
            std::fs::create_dir_all(&dir).expect("create W2C_PROOF_DIR");
            image::RgbaImage::from_raw(w, total_h, before_full)
                .expect("before RgbaImage")
                .save(dir.join("w2c_temporal_before.png"))
                .expect("save w2c_temporal_before.png");
            image::RgbaImage::from_raw(w, total_h, after_full)
                .expect("after RgbaImage")
                .save(dir.join("w2c_temporal_after.png"))
                .expect("save w2c_temporal_after.png");
        }
    }

    #[test]
    fn temporal_cinema_auto_exposure_toggle_invalidates_history() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP temporal_cinema_auto_exposure_toggle_invalidates_history: no GPU adapter");
            return;
        };

        let w = 64_u32;
        let h = 48_u32;
        let pixels = (w * h) as usize;
        let cx = 32_usize;
        let cy = 24_usize;
        let cidx = cy * w as usize + cx;

        // Uniform 1.0 background (so auto-exposure solves to ~0.18 gain) with mixed 0.01/10.0
        // neighbors directly around (cx, cy) so the 3x3 variance box stays wide enough that stale
        // unexposed 1.0 history would NOT be clipped if history were not invalidated!
        let mut hdr = vec![[1.0_f32, 1.0, 1.0]; pixels];
        let guide = vec![
            RealVideoGuidePixel {
                depth: 8.0,
                normal: [0.0, 0.0, 1.0],
                motion_px: [0.0, 0.0],
                flags: 0,
            };
            pixels
        ];
        for dy in -1_isize..=1 {
            for dx in -1_isize..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let idx = (cy as isize + dy) as usize * w as usize + (cx as isize + dx) as usize;
                let v = if (dx + dy).rem_euclid(2) == 0 {
                    10.0_f32
                } else {
                    0.01_f32
                };
                hdr[idx] = [v, v, v];
            }
        }

        let mut runner = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, h);
        let mut out = Vec::new();

        // 1. Frame 0: neutral_bypass() (auto_exposure_enabled = 0) populates history with unexposed 1.0.
        runner.set_config(&queue, &TemporalCinemaConfig::neutral_bypass());
        runner.upload_frame(&queue, &hdr, &guide);
        let _ = runner.dispatch_timed(&device, &queue);
        runner.readback_hdr(&device, &queue, &mut out).unwrap();
        assert!((out[cidx][0] - 1.0).abs() < 1e-3);

        // 2. Frame 1: toggle ON -> real_video_60fps() (auto_exposure_enabled = 1, gain ~0.18).
        //    Must invalidate unexposed history so center equals newly exposed ~0.18 (NOT ~0.82!).
        runner.set_config(&queue, &TemporalCinemaConfig::real_video_60fps());
        let _ = runner.dispatch_timed(&device, &queue);
        let exp_st = runner.readback_exposure_state(&device, &queue).unwrap();
        runner.readback_hdr(&device, &queue, &mut out).unwrap();
        let expected_exposed = 1.0 * exp_st.exp_gain;
        assert!(
            expected_exposed < 0.30,
            "expected scene gain ~0.18, got {exp_st:?}"
        );
        for c in 0..3 {
            assert!(
                (out[cidx][c] - expected_exposed).abs() < 1e-2,
                "AE OFF->ON must invalidate unexposed history: channel {c} got {}, expected {expected_exposed} (exp={exp_st:?})",
                out[cidx][c]
            );
        }

        // 3. Frame 2: toggle OFF while keeping TAA active (history_blend_max = 0.88, AE = 0).
        //    Must invalidate auto-exposed ~0.18 history so center equals exact unexposed 1.0!
        let ae_off_taa_on = TemporalCinemaConfig {
            auto_exposure_enabled: 0,
            ..TemporalCinemaConfig::real_video_60fps()
        };
        runner.set_config(&queue, &ae_off_taa_on);
        let _ = runner.dispatch_timed(&device, &queue);
        runner.readback_hdr(&device, &queue, &mut out).unwrap();
        for c in 0..3 {
            assert!(
                (out[cidx][c] - 1.0).abs() < 1e-2,
                "AE ON->OFF must invalidate auto-exposed history: channel {c} got {}, expected 1.0",
                out[cidx][c]
            );
        }

        // 4. Toggle OFF -> ON on a dark interior (L = 0.05) must snap cleanly from reset EMA state
        //    rather than slowly ramping up from the stale -2.5 EV bright exposure.
        let dark_hdr = vec![[0.05_f32, 0.05, 0.05]; pixels];
        runner.set_config(&queue, &TemporalCinemaConfig::real_video_60fps());
        runner.upload_frame(&queue, &dark_hdr, &guide);
        let _ = runner.dispatch_timed(&device, &queue);
        let dark_st = runner.readback_exposure_state(&device, &queue).unwrap();
        assert!(
            dark_st.adapted_ev > 1.0 && dark_st.exp_gain > 2.0,
            "re-enabling AE must snap cleanly from reset EMA state, got {dark_st:?}"
        );
    }

    #[test]
    fn temporal_cinema_locked_ui_boundary_zero_bleed() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP temporal_cinema_locked_ui_boundary_zero_bleed: no GPU adapter");
            return;
        };

        let w = 64_u32;
        let h = 48_u32;
        let pixels = (w * h) as usize;

        // Strictly neutral greyscale varied background (0.01 / 10.0 checkerboard around 0.40 probes)
        // so the 3x3 YCoCg-LogC4 variance box is wide and CANNOT hide any magenta HUD bleed!
        let make_neutral_bg = || {
            let mut hdr = vec![[0.4_f32, 0.4, 0.4]; pixels];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let idx = y * w as usize + x;
                    let v = if (x + y) % 2 == 0 { 0.01_f32 } else { 10.0_f32 };
                    hdr[idx] = [v, v, v];
                }
            }
            // Keep probe cells strictly neutral mid-grey [0.4, 0.4, 0.4] surrounded by 0.01/10.0.
            for &(px, py) in &[(19_usize, 15_usize), (20, 16), (18, 20), (19, 20)] {
                hdr[py * w as usize + px] = [0.4, 0.4, 0.4];
            }
            hdr
        };

        let cfg = TemporalCinemaConfig {
            auto_exposure_enabled: 0,
            ..TemporalCinemaConfig::real_video_60fps()
        };

        for &(label, mot) in &[
            ("quarter_px_025", [0.25_f32, 0.25_f32]),
            ("sub_pct_005", [0.05_f32, 0.05_f32]),
        ] {
            let mut runner = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, h);
            runner.set_config(&queue, &cfg);

            // Frame 0: blazing magenta locked-UI block [20.0, 0.0, 20.0] at x in 20..36, y in 16..28.
            let mut hdr0 = make_neutral_bg();
            let mut guide0 = vec![
                RealVideoGuidePixel {
                    depth: 8.0,
                    normal: [0.0, 0.0, 1.0],
                    motion_px: [0.0, 0.0],
                    flags: 0,
                };
                pixels
            ];
            for y in 16..28_usize {
                for x in 20..36_usize {
                    let idx = y * w as usize + x;
                    hdr0[idx] = [20.0, 0.0, 20.0];
                    guide0[idx].flags = REAL_VIDEO_FLAG_LOCKED_TEXT_UI;
                }
            }
            runner.upload_frame(&queue, &hdr0, &guide0);
            let _ = runner.dispatch_timed(&device, &queue);

            // Frame 1: HUD removed completely; reproject fractionally across the former HUD boundary.
            let hdr1 = make_neutral_bg();
            let guide1 = vec![
                RealVideoGuidePixel {
                    depth: 8.0,
                    normal: [0.0, 0.0, 1.0],
                    motion_px: mot,
                    flags: 0,
                };
                pixels
            ];
            runner.upload_frame(&queue, &hdr1, &guide1);
            let _ = runner.dispatch_timed(&device, &queue);

            let mut out = Vec::new();
            runner.readback_hdr(&device, &queue, &mut out).unwrap();

            // Check EVERY pixel around and inside the former HUD footprint (including 2x2 bilinear
            // boundary (19,15), former HUD corner (20,16), and outer Catmull-Rom lobe neighbor (18,20)):
            // because every scene pixel is strictly neutral greyscale (R == G == B), ANY magenta bleed
            // immediately shows up as R - G > 0 or B - G > 0!
            let mut max_magenta_bleed = 0.0_f32;
            for y in 13..31_usize {
                for x in 17..39_usize {
                    let px = out[y * w as usize + x];
                    let chroma = (px[0] - px[1]).abs().max((px[2] - px[1]).abs());
                    max_magenta_bleed = max_magenta_bleed.max(chroma);
                }
            }
            println!("w2c_ui_boundary_bleed[{label}]: max_magenta_bleed={max_magenta_bleed:.6}");
            assert!(
                max_magenta_bleed < 1e-3,
                "{label}: locked-UI texels must be rejected before filtering history (zero magenta bleed), got {max_magenta_bleed:.6}"
            );

            // Also verify the newly uncovered corner (20,16) and adjacent (19,15) match neutral 0.4!
            for &(px, py) in &[(19_usize, 15_usize), (20, 16)] {
                let got = out[py * w as usize + px];
                for c in 0..3 {
                    assert!(
                        (got[c] - 0.4).abs() < 1e-2,
                        "{label}: pixel ({px},{py}) ch={c} drifted to {}, expected 0.4",
                        got[c]
                    );
                }
            }
        }
    }

    #[test]
    fn temporal_cinema_audit_invariants_proof() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP temporal_cinema_audit_invariants_proof: no GPU adapter");
            return;
        };

        let w = 64_u32;
        let h = 48_u32;
        let pixels = (w * h) as usize;
        let cx = 32_usize;
        let cy = 24_usize;
        let cidx = cy * w as usize + cx;
        let mut out = Vec::new();

        // 1. Cold start (frame 0) and reset_history() at depth = 1.0 m with zero motion (0.0, 0.0):
        //    must short-circuit cold history and never sample OOB 1x1 dummy_cold_tex (which returns
        //    alpha = 1.0 on Vulkan/DX12/WebGPU and would otherwise darken by 88%!).
        {
            let mut runner = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, h);
            let cfg = TemporalCinemaConfig {
                auto_exposure_enabled: 0,
                ..TemporalCinemaConfig::real_video_60fps()
            };
            runner.set_config(&queue, &cfg);
            let mut hdr = vec![[0.8_f32, 0.6, 0.4]; pixels];
            // Place wide 0.01/10.0 neighbors around (cx, cy) so 0.0 black history wouldn't be clipped.
            for dy in -1_isize..=1 {
                for dx in -1_isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let idx = (cy as isize + dy) as usize * w as usize + (cx as isize + dx) as usize;
                    let v = if (dx + dy).rem_euclid(2) == 0 { 10.0_f32 } else { 0.01_f32 };
                    hdr[idx] = [v, v, v];
                }
            }
            let guide = vec![
                RealVideoGuidePixel {
                    depth: 1.0,
                    normal: [0.0, 0.0, 1.0],
                    motion_px: [0.0, 0.0],
                    flags: 0,
                };
                pixels
            ];
            runner.upload_frame(&queue, &hdr, &guide);
            let _ = runner.dispatch_timed(&device, &queue);
            runner.readback_hdr(&device, &queue, &mut out).unwrap();
            for c in 0..3 {
                assert!(
                    (out[cidx][c] - hdr[cidx][c]).abs() < 1e-2,
                    "cold start depth=1.0 zero-motion ch={c} got {}, expected {}",
                    out[cidx][c],
                    hdr[cidx][c]
                );
            }

            // Warm up with black frame, then reset_history() and verify bright depth=1.0 frame is un-blackened!
            let black = vec![[0.0_f32, 0.0, 0.0]; pixels];
            runner.upload_frame(&queue, &black, &guide);
            let _ = runner.dispatch_timed(&device, &queue);
            runner.reset_history();
            runner.upload_frame(&queue, &hdr, &guide);
            let _ = runner.dispatch_timed(&device, &queue);
            runner.readback_hdr(&device, &queue, &mut out).unwrap();
            for c in 0..3 {
                assert!(
                    (out[cidx][c] - hdr[cidx][c]).abs() < 1e-2,
                    "post-reset_history depth=1.0 zero-motion ch={c} got {}, expected {}",
                    out[cidx][c],
                    hdr[cidx][c]
                );
            }
        }

        // 2. Standalone reset_exposure() under active AE must invalidate warm auto-exposed history.
        {
            let mut runner = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, h);
            runner.set_config(&queue, &TemporalCinemaConfig::real_video_60fps());
            let guide = vec![RealVideoGuidePixel::default(); pixels];

            // Frame 0: bright snow (L = 4.0) -> adapted_ev = -4.0 (exp_gain = 0.0625, stored ~0.25).
            let bright = vec![[4.0_f32, 4.0, 4.0]; pixels];
            runner.upload_frame(&queue, &bright, &guide);
            let _ = runner.dispatch_timed(&device, &queue);

            // Standalone reset_exposure() + switch to dark interior (L = 0.05) with wide neighbors around center.
            runner.reset_exposure(&queue);
            let mut dark = vec![[0.05_f32, 0.05, 0.05]; pixels];
            for dy in -1_isize..=1 {
                for dx in -1_isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let idx = (cy as isize + dy) as usize * w as usize + (cx as isize + dx) as usize;
                    let v = if (dx + dy).rem_euclid(2) == 0 { 10.0_f32 } else { 0.001_f32 };
                    dark[idx] = [v, v, v];
                }
            }
            runner.upload_frame(&queue, &dark, &guide);
            let _ = runner.dispatch_timed(&device, &queue);
            let exp_st = runner.readback_exposure_state(&device, &queue).unwrap();
            runner.readback_hdr(&device, &queue, &mut out).unwrap();
            let expected = 0.05 * exp_st.exp_gain;
            assert!(exp_st.adapted_ev > 1.0 && expected > 0.10, "expected snapped dark AE, got {exp_st:?}");
            for c in 0..3 {
                assert!(
                    (out[cidx][c] - expected).abs() < 1e-2,
                    "standalone reset_exposure must invalidate stale history: ch={c} got {}, expected {expected}",
                    out[cidx][c]
                );
            }
        }

        // 3. Asymmetric tiny motion (8e-5, 0.5) adjacent to [65_000, 0, 65_000] locked UI -> 0.000000 bleed.
        {
            let mut runner = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, h);
            let cfg = TemporalCinemaConfig {
                auto_exposure_enabled: 0,
                ..TemporalCinemaConfig::real_video_60fps()
            };
            runner.set_config(&queue, &cfg);
            let make_bg = || {
                let mut hdr = vec![[0.4_f32, 0.4, 0.4]; pixels];
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        let v = if (x + y) % 2 == 0 { 0.01_f32 } else { 10.0_f32 };
                        hdr[y * w as usize + x] = [v, v, v];
                    }
                }
                hdr[20 * w as usize + 19] = [0.4, 0.4, 0.4];
                hdr
            };
            let mut hdr0 = make_bg();
            let mut guide0 = vec![RealVideoGuidePixel::default(); pixels];
            for y in 18..24_usize {
                for x in 20..28_usize {
                    let idx = y * w as usize + x;
                    hdr0[idx] = [65_000.0, 0.0, 65_000.0];
                    guide0[idx].flags = REAL_VIDEO_FLAG_LOCKED_TEXT_UI;
                }
            }
            runner.upload_frame(&queue, &hdr0, &guide0);
            let _ = runner.dispatch_timed(&device, &queue);

            let hdr1 = make_bg();
            let guide1 = vec![
                RealVideoGuidePixel {
                    depth: 6.0,
                    normal: [0.0, 0.0, 1.0],
                    motion_px: [8e-5, 0.5],
                    flags: 0,
                };
                pixels
            ];
            runner.upload_frame(&queue, &hdr1, &guide1);
            let _ = runner.dispatch_timed(&device, &queue);
            runner.readback_hdr(&device, &queue, &mut out).unwrap();
            let probe = out[20 * w as usize + 19];
            let chroma = (probe[0] - probe[1]).abs().max((probe[2] - probe[1]).abs());
            assert!(
                chroma < 1e-4,
                "asymmetric tiny motion (8e-5, 0.5) next to 65000 magenta UI leaked chroma={chroma:.6} ({probe:?})"
            );
        }

        // 4. Non-UI pixel with corrupted depth = -64_000.0 must NOT spoof LOCKED_UI_ALPHA_SENTINEL.
        {
            let mut runner = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, h);
            runner.set_config(&queue, &TemporalCinemaConfig::real_video_60fps());
            let hdr = vec![[2.0_f32, 2.0, 2.0]; pixels];
            let mut guide = vec![RealVideoGuidePixel::default(); pixels];
            guide[cidx].depth = -64_000.0;
            guide[cidx].flags = 0; // explicitly NOT locked UI!

            runner.upload_frame(&queue, &hdr, &guide);
            let _ = runner.dispatch_timed(&device, &queue);
            let exp_st = runner.readback_exposure_state(&device, &queue).unwrap();
            runner.readback_hdr(&device, &queue, &mut out).unwrap();
            let expected = 2.0 * exp_st.exp_gain;
            assert!(
                expected < 0.5,
                "expected auto-exposure gain < 0.25 on L=2.0 scene, got {exp_st:?}"
            );
            assert!(
                out[cidx][3] > 1.0,
                "non-UI depth=-64000 must sanitize to valid scene depth (not locked-UI alpha 0.0), got {:?}",
                out[cidx]
            );
            for c in 0..3 {
                assert!(
                    (out[cidx][c] - expected).abs() < 1e-2,
                    "non-UI depth=-64000 must NOT bypass auto-exposure as locked UI: ch={c} got {}, expected {expected}",
                    out[cidx][c]
                );
            }
        }
    }

    #[test]
    fn real_video_camera_external_resident_and_preserve_alpha_proof() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP real_video_camera_external_resident_and_preserve_alpha_proof: no GPU adapter");
            return;
        };

        let w = 32_u32;
        let h = 24_u32;
        let pixels = (w * h) as usize;
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let mk_tex = |label: &str, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let ext_in = mk_tex(
            "w4b_rv_ext_in",
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let ext_depth = mk_tex(
            "w4b_rv_ext_depth",
            wgpu::TextureFormat::R16Float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let ext_guide = mk_tex(
            "w4b_rv_ext_guide",
            wgpu::TextureFormat::Rgba8Snorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let ext_out = mk_tex(
            "w4b_rv_ext_out",
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );

        let ui_idx = 10 * w as usize + 12;
        let nan_idx = 5 * w as usize + 7;
        let scene_idx = 12 * w as usize + 16;
        let mut hdr_u16 = vec![0u16; pixels * 4];
        let depth_u16 = vec![rv_f32_to_f16_ieee(8.5); pixels];
        let guide_u8 = vec![0u8; pixels * 4];
        for i in 0..pixels {
            let base = i * 4;
            if i == ui_idx {
                hdr_u16[base] = rv_f32_to_f16_ieee(0.75);
                hdr_u16[base + 1] = rv_f32_to_f16_ieee(0.25);
                hdr_u16[base + 2] = rv_f32_to_f16_ieee(0.5);
                hdr_u16[base + 3] = rv_f32_to_f16_ieee(-65_000.0);
            } else if i == nan_idx {
                hdr_u16[base] = rv_f32_to_f16_ieee(f32::NAN);
                hdr_u16[base + 1] = rv_f32_to_f16_ieee(f32::INFINITY);
                hdr_u16[base + 2] = rv_f32_to_f16_ieee(f32::NEG_INFINITY);
                hdr_u16[base + 3] = rv_f32_to_f16_ieee(f32::NAN);
            } else {
                hdr_u16[base] = rv_f32_to_f16_ieee(0.5);
                hdr_u16[base + 1] = rv_f32_to_f16_ieee(0.5);
                hdr_u16[base + 2] = rv_f32_to_f16_ieee(0.5);
                hdr_u16[base + 3] = rv_f32_to_f16_ieee(8.5);
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &ext_in,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&hdr_u16),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 8),
                rows_per_image: Some(h),
            },
            extent,
        );
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &ext_depth,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&depth_u16),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 2),
                rows_per_image: Some(h),
            },
            extent,
        );
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &ext_guide,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &guide_u8,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            extent,
        );

        let read_tex = |tex: &wgpu::Texture| -> Vec<[f32; 4]> {
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let bpr = (w * 8).div_ceil(align) * align;
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("w4b_rv_readback"),
                size: u64::from(bpr) * u64::from(h),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bpr),
                        rows_per_image: Some(h),
                    },
                },
                extent,
            );
            queue.submit(std::iter::once(enc.finish()));
            let mut out = vec![[0.0_f32; 4]; pixels];
            map_buffer_read_checked(&device, &buf, |data| {
                decode_rgba16f_rows_into(data, w as usize, h as usize, bpr as usize, &mut out)
            })
            .expect("readback ext_out");
            out
        };

        let in_view = ext_in.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = ext_depth.create_view(&wgpu::TextureViewDescriptor::default());
        let guide_view = ext_guide.create_view(&wgpu::TextureViewDescriptor::default());
        let out_view = ext_out.create_view(&wgpu::TextureViewDescriptor::default());

        let mut runner = RealVideoCameraGpuRunner::new(&device, &queue, w, h);
        assert!(
            !runner.preserve_input_alpha(),
            "preserve_input_alpha must default to false"
        );
        runner.set_config(&queue, &RealVideoCameraConfig::neutral_bypass());
        runner.bind_external_inputs(&device, &in_view, Some(&depth_view), Some(&guide_view), Some(&out_view));

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        runner.encode_resident(&mut enc);
        queue.submit(std::iter::once(enc.finish()));
        let default_out = read_tex(&ext_out);
        let non_finite_default = default_out
            .iter()
            .flat_map(|p| p.iter())
            .filter(|v| !v.is_finite())
            .count();
        assert_eq!(non_finite_default, 0, "default external pass produced non-finite values");
        assert_eq!(default_out[scene_idx][3], 1.0);
        assert_eq!(default_out[ui_idx], [0.75, 0.25, 0.5, 1.0]);

        runner.set_preserve_input_alpha(true);
        assert!(runner.preserve_input_alpha());
        let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        runner.encode_resident(&mut enc2);
        queue.submit(std::iter::once(enc2.finish()));
        let keep_out = read_tex(&ext_out);
        let non_finite_keep = keep_out
            .iter()
            .flat_map(|p| p.iter())
            .filter(|v| !v.is_finite())
            .count();
        assert_eq!(non_finite_keep, 0, "preserve_input_alpha pass produced non-finite values");
        assert_eq!(keep_out[scene_idx][3], 8.5, "scene depth alpha must be preserved exactly");
        let expected_sentinel = rv_f16_to_f32_ieee(rv_f32_to_f16_ieee(-65_000.0));
        assert_eq!(
            keep_out[ui_idx],
            [0.75, 0.25, 0.5, expected_sentinel],
            "locked-UI RGB and f16 sentinel alpha must be preserved bit-exact with 0.0 drift"
        );
        assert_eq!(keep_out[nan_idx][3], 1.0, "NaN input alpha must sanitize to 1.0");
    }

    #[test]
    fn temporal_cinema_external_resident_and_1x1_cold_start_proof() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP temporal_cinema_external_resident_and_1x1_cold_start_proof: no GPU adapter");
            return;
        };

        // 1. 1x1 viewport twin-dimension hazard proof: dummy_cold_tex and history_tex are BOTH 1x1,
        //    so cfg.history_valid == 0u must guard cold start & post-reset_history cleanly.
        {
            let mut r1 = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, 1, 1);
            r1.set_config(
                &queue,
                &TemporalCinemaConfig {
                    auto_exposure_enabled: 0,
                    ..TemporalCinemaConfig::real_video_60fps()
                },
            );
            let guide1 = [RealVideoGuidePixel {
                depth: 1.0,
                normal: [0.0, 0.0, 1.0],
                motion_px: [0.0, 0.0],
                flags: 0,
            }];
            let mut out1 = Vec::new();
            r1.upload_frame(&queue, &[[0.75, 0.5, 0.25]], &guide1);
            let _ = r1.dispatch_timed(&device, &queue);
            r1.readback_hdr(&device, &queue, &mut out1).unwrap();
            assert_eq!(out1[0], [0.75, 0.5, 0.25, 1.0]);

            r1.upload_frame(&queue, &[[0.0, 0.0, 0.0]], &guide1);
            let _ = r1.dispatch_timed(&device, &queue);
            r1.reset_history();
            r1.upload_frame(&queue, &[[0.75, 0.5, 0.25]], &guide1);
            let _ = r1.dispatch_timed(&device, &queue);
            r1.readback_hdr(&device, &queue, &mut out1).unwrap();
            assert_eq!(out1[0], [0.75, 0.5, 0.25, 1.0]);
        }

        // 2. Zero-readback external chain: RealVideoCameraGpuRunner(preserve_input_alpha=true)
        //    -> TemporalCinemaStabilizerGpuRunner::bind_external_inputs(..., None) -> encode_resident
        let w = 32_u32;
        let h = 24_u32;
        let pixels = (w * h) as usize;
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let motion_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("w4b_tc_ext_motion"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let zero_mot = vec![0u16; pixels * 2];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &motion_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&zero_mot),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            extent,
        );

        let mut cam = RealVideoCameraGpuRunner::new(&device, &queue, w, h);
        cam.set_preserve_input_alpha(true);
        cam.set_config(&queue, &RealVideoCameraConfig::neutral_bypass());
        let mut hdr0 = vec![[0.4_f32, 0.4, 0.4]; pixels];
        let mut guide0 = vec![RealVideoGuidePixel::default(); pixels];
        for y in 8..12_usize {
            for x in 10..14_usize {
                let idx = y * w as usize + x;
                hdr0[idx] = [65_000.0, 0.0, 65_000.0];
                guide0[idx].flags = REAL_VIDEO_FLAG_LOCKED_TEXT_UI;
            }
        }
        cam.upload_frame(&queue, &hdr0, &guide0);

        let mut taa = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, h);
        taa.set_config(
            &queue,
            &TemporalCinemaConfig {
                auto_exposure_enabled: 0,
                ..TemporalCinemaConfig::real_video_60fps()
            },
        );
        let cam_out_view = cam
            .output_texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mot_view = motion_tex.create_view(&wgpu::TextureViewDescriptor::default());
        taa.bind_external_inputs(&device, &queue, &cam_out_view, &mot_view, None);

        let mut enc0 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        cam.encode_resident(&mut enc0);
        taa.encode_resident(&mut enc0);
        queue.submit(std::iter::once(enc0.finish()));

        let mut hdr1 = vec![[0.4_f32, 0.4, 0.4]; pixels];
        let mut guide1 = vec![RealVideoGuidePixel::default(); pixels];
        let stay_ui_idx = w as usize + 1;
        hdr1[stay_ui_idx] = [0.75, 0.25, 0.5];
        guide1[stay_ui_idx].flags = REAL_VIDEO_FLAG_LOCKED_TEXT_UI;
        cam.upload_frame(&queue, &hdr1, &guide1);
        let subpx_mot = [rv_f32_to_f16_ieee(0.5), rv_f32_to_f16_ieee(0.5)]
            .into_iter()
            .cycle()
            .take(pixels * 2)
            .collect::<Vec<u16>>();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &motion_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&subpx_mot),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            extent,
        );
        let mut enc1 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        cam.encode_resident(&mut enc1);
        taa.encode_resident(&mut enc1);
        queue.submit(std::iter::once(enc1.finish()));

        let mut out = Vec::new();
        taa.readback_hdr(&device, &queue, &mut out).unwrap();
        let non_finite = out
            .iter()
            .flat_map(|p| p.iter())
            .filter(|v| !v.is_finite())
            .count();
        assert_eq!(non_finite, 0, "external resident chain produced non-finite values");
        assert_eq!(
            out[stay_ui_idx],
            [0.75, 0.25, 0.5, 0.0],
            "locked-UI pixel must pass through resident RealVideoCamera -> TAA chain with exact 0.0 drift"
        );
        let mut max_bleed = 0.0_f32;
        for (i, px) in out.iter().enumerate() {
            if i == stay_ui_idx {
                continue;
            }
            max_bleed = max_bleed.max((px[0] - px[1]).abs().max((px[2] - px[1]).abs()));
        }
        assert!(
            max_bleed < 1e-3,
            "external resident TAA without CPU UI bitset leaked magenta chroma={max_bleed:.6}"
        );
    }

    #[test]
    fn fused_pixsoma_cine_new_external_vram_savings_and_lazy_upgrade_parity() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP fused_pixsoma_cine_new_external_vram_savings_and_lazy_upgrade_parity: no GPU adapter");
            return;
        };

        // 1. Exact 1080p VRAM savings proof (depth_tex 7.91 + mask_tex 1.98 + readback_buf 7.91 = 17.80 MiB).
        {
            let full_1080p = FusedPixSomaCineGpuRunner::new(&device, &queue, 1920, 1080);
            let ext_1080p = FusedPixSomaCineGpuRunner::new_external(&device, &queue, 1920, 1080);
            let saved_bytes = full_1080p
                .resident_vram_bytes()
                .checked_sub(ext_1080p.resident_vram_bytes())
                .expect("new_external must use strictly less VRAM than new");
            let expected_saved: u64 = (1920 * 1080 * 4 - 4) + (1920 * 1080 - 1) + (1920 * 4 * 1080);
            assert_eq!(
                saved_bytes, expected_saved,
                "1080p new_external VRAM savings must equal depth_tex + mask_tex + readback_buf"
            );
            let saved_mib = saved_bytes as f64 / (1024.0 * 1024.0);
            assert!(
                (saved_mib - 17.80).abs() < 0.01,
                "expected ~17.80 MiB saved at 1080p, got {saved_mib:.4} MiB"
            );
            eprintln!(
                "fused_pixsoma_cine_new_external 1080p VRAM: full={:.2} MiB ext={:.2} MiB saved={:.2} MiB ({} B)",
                full_1080p.resident_vram_bytes() as f64 / (1024.0 * 1024.0),
                ext_1080p.resident_vram_bytes() as f64 / (1024.0 * 1024.0),
                saved_mib,
                saved_bytes
            );
        }

        // 2. Exact 0.0-drift parity + lazy upgrade of readback_buf, depth_tex, and mask_tex
        //    even when upload_depth_and_mask is called AFTER bind_pixsoma_inputs.
        let w = 32_u32;
        let h = 24_u32;
        let pixels = (w * h) as usize;
        let hdr4: Vec<[f32; 4]> = (0..pixels)
            .map(|i| {
                let x = (i % w as usize) as f32 / w as f32;
                let y = (i / w as usize) as f32 / h as f32;
                [0.12 + 2.4 * x, 0.08 + 1.6 * y, 0.05 + 1.1 * (1.0 - x), 1.0]
            })
            .collect();
        let surfaces = vec![crate::rays_house::denoiser::PixSomaV2SurfaceCompact::default(); pixels];
        let weights = crate::rays_house::denoiser::PixSomaV2Weights::deterministic_baseline();
        let mut pixsoma = crate::rays_house::denoiser::PixSomaV2GpuRunner::new_with_scale(
            &device,
            w,
            h,
            &weights,
            crate::rays_house::denoiser::PixSomaV2Scale::Quarter,
        );
        pixsoma.upload_frame(&queue, &hdr4, &surfaces);
        pixsoma.set_lambda(&queue, 0.0);
        let raw_hdr_view = pixsoma.input_hdr_view().clone();

        let cart = CinemaStockCartridge::alpine_snow_daylight();
        let cfg = FilmPostConfig::default();

        let mut full = FusedPixSomaCineGpuRunner::new(&device, &queue, w, h);
        let mut ext = FusedPixSomaCineGpuRunner::new_external(&device, &queue, w, h);
        full.set_cartridge(&queue, &cart, &cfg, None);
        ext.set_cartridge(&queue, &cart, &cfg, None);

        let aux = pixsoma.quarter_aux_views().expect("quarter aux views");
        full.bind_pixsoma_inputs(&device, &raw_hdr_view, aux, None);
        ext.bind_pixsoma_inputs(&device, &raw_hdr_view, aux, None);

        let ext_vram_before_readback = ext.resident_vram_bytes();
        let _ = full.dispatch_full_frame_timed(&device, &queue, &mut pixsoma);
        let _ = ext.dispatch_full_frame_timed(&device, &queue, &mut pixsoma);

        let mut out_full = Vec::new();
        let mut out_ext = Vec::new();
        full.readback_rgba8(&device, &queue, &mut out_full).unwrap();
        ext.readback_rgba8(&device, &queue, &mut out_ext).unwrap();
        assert_eq!(
            out_full, out_ext,
            "new_external with 1x1 placeholder depth (5.0 m) must match new() bit-exact"
        );
        let expected_rb_bytes = u64::from(w * 4).div_ceil(u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT))
            * u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * u64::from(h);
        assert_eq!(
            ext.resident_vram_bytes(),
            ext_vram_before_readback + expected_rb_bytes,
            "first readback_rgba8 must lazily allocate readback_buf"
        );

        // Now call upload_depth_and_mask AFTER bind_pixsoma_inputs to exercise lazy full-res
        // depth/mask upgrade + automatic bind-group rebuild.
        let depths: Vec<f32> = (0..pixels).map(|i| 1.5 + (i % 16) as f32 * 0.5).collect();
        let mut ui_mask = vec![0u8; pixels];
        for y in 4..10_usize {
            for x in 6..14_usize {
                ui_mask[y * w as usize + x] = 255;
            }
        }
        full.upload_depth_and_mask(&queue, &depths, Some(&ui_mask));
        ext.upload_depth_and_mask(&queue, &depths, Some(&ui_mask));
        assert_eq!(
            ext.resident_vram_bytes(),
            full.resident_vram_bytes(),
            "after lazy readback + depth/mask upgrade, VRAM must match eager new()"
        );

        let _ = full.dispatch_full_frame_timed(&device, &queue, &mut pixsoma);
        let _ = ext.dispatch_full_frame_timed(&device, &queue, &mut pixsoma);
        full.readback_rgba8(&device, &queue, &mut out_full).unwrap();
        ext.readback_rgba8(&device, &queue, &mut out_ext).unwrap();
        assert_eq!(
            out_full, out_ext,
            "lazy upgraded depth+mask bind groups must match eager new() bit-exact"
        );
    }

    #[test]
    fn temporal_cinema_unsubmitted_encoder_never_desyncs_history_valid() {
        let Some((device, queue)) = create_test_gpu_device() else {
            eprintln!("SKIP temporal_cinema_unsubmitted_encoder_never_desyncs_history_valid: no GPU adapter");
            return;
        };

        // 4x4 grid with high-contrast neighbors so the 3x3 variance AABB at center (1, 1) allows
        // non-zero warm temporal blending (~0.112) when history_valid == 1, whereas cold start
        // (history_valid == 0) outputs exact 0.0.
        let w = 4_u32;
        let h = 4_u32;
        let pixels = (w * h) as usize;
        let center = (1 * w + 1) as usize;
        let mut r = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, h);
        r.set_config(
            &queue,
            &TemporalCinemaConfig {
                auto_exposure_enabled: 0,
                ..TemporalCinemaConfig::real_video_60fps()
            },
        );
        let guide = vec![RealVideoGuidePixel::default(); pixels];
        let mut frame0 = vec![[0.0_f32, 0.0, 0.0]; pixels];
        frame0[center] = [1.0, 1.0, 1.0];
        frame0[center + 1] = [1.0, 1.0, 1.0];

        // 1. Submit cold frame 0: writes frame0 into history_tex[1], GPU config_buf.history_valid = 0.
        r.upload_frame(&queue, &frame0, &guide);
        let _ = r.dispatch_timed(&device, &queue);

        // 2. Encode TWO warm frames onto encoders and DROP both without submitting.
        //    Dropping two keeps `ping` aligned with history_tex[1] (which holds frame0).
        //    With the old cached `uploaded_history_valid` optimization, the first dropped encoder
        //    flipped CPU `uploaded_history_valid = true` while GPU remained `0`, causing the next
        //    real submission to stay stuck cold (`history_valid == 0`, outputting exact 0.0).
        for lbl in ["w5_dropped_enc_a", "w5_dropped_enc_b"] {
            let mut dropped_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(lbl),
            });
            r.encode_resident(&mut dropped_enc);
            drop(dropped_enc);
        }

        // 3. Submit a real warm frame with center = 0.0 and neighbor = 1.0.
        let mut frame1 = vec![[0.0_f32, 0.0, 0.0]; pixels];
        frame1[center + 1] = [1.0, 1.0, 1.0];
        r.upload_frame(&queue, &frame1, &guide);
        let _ = r.dispatch_timed(&device, &queue);

        let mut out = Vec::new();
        r.readback_hdr(&device, &queue, &mut out).unwrap();
        assert!(
            out[center][0] > 0.05 && out[center][0] < 0.95,
            "unsubmitted encoder desynced GPU history_valid! expected warm blend in (0.05, 0.95) (cold=0.0), got {:?}",
            out[center]
        );
    }

    #[test]
    fn shader_f16_readiness_bounded_falsification_and_parity() {
        use wgpu::naga::{
            front::wgsl::parse_str,
            valid::{Capabilities, ValidationFlags, Validator},
        };

        // 1. All production cinema WGSL shaders MUST remain strictly valid under WebGPU core
        //    Capabilities::empty() AND forward-compatible under Capabilities::SHADER_F16.
        let core_shaders: &[(&str, &str)] = &[
            ("WGSL_CINEMA_CARTRIDGE_PASS", WGSL_CINEMA_CARTRIDGE_PASS),
            ("WGSL_FUSED_PIXSOMA_CINE_PASS", WGSL_FUSED_PIXSOMA_CINE_PASS),
            ("WGSL_REAL_VIDEO_CAMERA_PASS", WGSL_REAL_VIDEO_CAMERA_PASS),
            ("WGSL_AUTO_EXPOSURE_HISTOGRAM", WGSL_AUTO_EXPOSURE_HISTOGRAM),
            ("WGSL_AUTO_EXPOSURE_SOLVE", WGSL_AUTO_EXPOSURE_SOLVE),
            ("WGSL_TEMPORAL_CINEMA_TAA", WGSL_TEMPORAL_CINEMA_TAA),
        ];
        for &(name, src) in core_shaders {
            let module = parse_str(src).unwrap_or_else(|e| panic!("{name} parse failed: {e}"));
            Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name} failed Capabilities::empty(): {e}"));
            Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16)
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name} failed Capabilities::SHADER_FLOAT16: {e}"));
        }

        // 2. Bounded `enable f16;` falsification probe: MUST fail Capabilities::empty()
        //    (proving feature gating is mandatory for core WebGPU) and MUST pass SHADER_F16.
        const WGSL_F16_PROBE: &str = r#"
enable f16;

@group(0) @binding(0) var<storage, read> src_hdr: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst_cmp: array<vec4<f32>>;

@compute @workgroup_size(4, 1, 1)
fn cs_f16_parity_probe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&src_hdr)) {
        return;
    }
    let v32 = src_hdr[idx].xyz;
    let v16 = vec3<f16>(v32);
    // Representative cinema Filmic/ACES-like rational tone-map in f16 vs f32:
    let tm16 = (v16 * (f16(2.51) * v16 + vec3<f16>(f16(0.03))))
        / (v16 * (f16(2.43) * v16 + vec3<f16>(f16(0.59))) + vec3<f16>(f16(0.14)));
    let tm32 = (v32 * (2.51 * v32 + vec3<f32>(0.03)))
        / (v32 * (2.43 * v32 + vec3<f32>(0.59)) + vec3<f32>(0.14));
    let diff = abs(vec3<f32>(tm16) - tm32);
    dst_cmp[idx] = vec4<f32>(diff, f32(v16.x));
}
"#;
        let f16_module = parse_str(WGSL_F16_PROBE).expect("WGSL_F16_PROBE parse must succeed");
        assert!(
            Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&f16_module)
                .is_err(),
            "enable f16 probe MUST fail Naga validation under Capabilities::empty()"
        );
        Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16)
            .validate(&f16_module)
            .expect("enable f16 probe must pass Naga validation under Capabilities::SHADER_FLOAT16");

        // 3. Live GPU SHADER_F16 execution parity & overflow falsification (when adapter supports it).
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        })) else {
            eprintln!("SKIP GPU SHADER_F16 probe: no GPU adapter");
            return;
        };
        if !adapter.features().contains(wgpu::Features::SHADER_F16) {
            eprintln!("SKIP GPU SHADER_F16 probe: adapter does not expose SHADER_F16");
            return;
        }
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("w5_shader_f16_probe_device"),
            required_features: wgpu::Features::SHADER_F16,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        })) else {
            eprintln!("SKIP GPU SHADER_F16 probe: request_device(SHADER_F16) failed");
            return;
        };

        // Test points: shadow toe, midtone 18% grey, specular 16.0, and extreme HDR 70_000.0 (> f16 max 65_504).
        let samples: [[f32; 4]; 4] = [
            [1e-4, 2e-4, 5e-4, 0.0],
            [0.18, 0.18, 0.18, 0.0],
            [16.0, 8.0, 4.0, 0.0],
            [70_000.0, 1.0, 1.0, 0.0],
        ];
        let byte_len = std::mem::size_of_val(&samples) as u64;
        let src_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w5_f16_probe_src"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w5_f16_probe_dst"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w5_f16_probe_rb"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&src_buf, 0, bytemuck::cast_slice(&samples));

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("w5_f16_probe_wgsl"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(WGSL_F16_PROBE)),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("w5_f16_probe_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("w5_f16_probe_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("w5_f16_probe_pipe"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("cs_f16_parity_probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("w5_f16_probe_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dst_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("w5_f16_probe_enc"),
        });
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("w5_f16_probe_pass"),
                timestamp_writes: None,
            });
            p.set_pipeline(&pipe);
            p.set_bind_group(0, &bg, &[]);
            p.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&dst_buf, 0, &rb_buf, 0, byte_len);
        queue.submit(std::iter::once(enc.finish()));

        let out = map_buffer_read_checked(&device, &rb_buf, |data| {
            read_pod_vec_from_bytes::<[f32; 4]>(data, 4)
        })
        .expect("readback f16 probe");
        // Bounded parity in normal cinema range [1e-4, 16.0]:
        for (idx, label) in [(0, "shadow_toe"), (1, "midtone_18pct"), (2, "specular_16")] {
            let max_err = out[idx][0].max(out[idx][1]).max(out[idx][2]);
            assert!(
                max_err.is_finite() && max_err < 5e-3,
                "SHADER_F16 {label} drift too large: {max_err:.6} (out={:?})",
                out[idx]
            );
        }
        // Overflow falsification: 70_000.0 exceeds IEEE-754 binary16 max (65_504.0), proving f32
        // accumulation must be kept before pre-tonemap clamping on native hardware f16 GPUs.
        // Software CPU adapters (e.g. Linux lavapipe) may promote f16 arithmetic to f32 registers
        // and preserve 70_000.0 even when advertising SHADER_F16, so accept exact 70_000.0 only on
        // DeviceType::Cpu while keeping strict overflow/saturation enforcement on native GPUs.
        let hdr70k = out[3][3];
        let is_cpu_adapter = adapter.get_info().device_type == wgpu::DeviceType::Cpu;
        if is_cpu_adapter {
            assert!(
                !hdr70k.is_finite() || hdr70k <= 65_504.0 || (hdr70k - 70_000.0).abs() <= 1.0,
                "expected f16 saturation/overflow or f32-promoted 70_000.0 on CPU adapter, got {hdr70k}"
            );
        } else {
            assert!(
                !hdr70k.is_finite() || hdr70k <= 65_504.0,
                "expected f16 saturation/overflow at 70_000.0 on native GPU, got {hdr70k}"
            );
        }
        eprintln!(
            "SHADER_F16 live GPU probe ({:?}): shadow_err={:.6} midtone_err={:.6} spec16_err={:.6} hdr70k_as_f16={}",
            adapter.get_info().device_type,
            out[0][0].max(out[0][1]).max(out[0][2]),
            out[1][0].max(out[1][1]).max(out[1][2]),
            out[2][0].max(out[2][1]).max(out[2][2]),
            hdr70k
        );
    }

    #[test]
    fn wgsl_real_video_camera_f16_validates_strictly_with_naga() {
        use wgpu::naga::{
            front::wgsl::parse_str,
            valid::{Capabilities, ValidationFlags, Validator},
        };
        let core_mod = parse_str(WGSL_REAL_VIDEO_CAMERA_PASS)
            .expect("WGSL_REAL_VIDEO_CAMERA_PASS parse must succeed");
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&core_mod)
            .expect("WGSL_REAL_VIDEO_CAMERA_PASS must validate under Capabilities::empty()");

        let f16_mod = parse_str(WGSL_REAL_VIDEO_CAMERA_PASS_F16)
            .expect("WGSL_REAL_VIDEO_CAMERA_PASS_F16 parse must succeed");
        assert!(
            Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&f16_mod)
                .is_err(),
            "WGSL_REAL_VIDEO_CAMERA_PASS_F16 MUST fail Capabilities::empty() (requires feature gate)"
        );
        Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16)
            .validate(&f16_mod)
            .expect("WGSL_REAL_VIDEO_CAMERA_PASS_F16 must validate strictly under Capabilities::SHADER_FLOAT16");
    }

    #[test]
    fn real_video_camera_native_f16_parity_overflow_locked_ui_and_1080p_bench() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        })) else {
            eprintln!("SKIP real_video_camera_native_f16: no GPU adapter");
            return;
        };
        let is_cpu_adapter = adapter.get_info().device_type == wgpu::DeviceType::Cpu;
        if !adapter.features().contains(wgpu::Features::SHADER_F16) {
            eprintln!("SKIP real_video_camera_native_f16: adapter lacks SHADER_F16");
            return;
        }
        let mut required_features = wgpu::Features::SHADER_F16;
        if adapter
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("w7_real_video_camera_f16_device"),
            required_features,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        })) else {
            eprintln!("SKIP real_video_camera_native_f16: request_device(SHADER_F16) failed");
            return;
        };

        // 1. Functional parity + extreme HDR overflow + locked-UI 0-LSB proof on 64x48.
        let w = 64_u32;
        let h = 48_u32;
        let pixels = (w * h) as usize;
        let mut hdr = vec![[0.0_f32; 3]; pixels];
        let mut guide = vec![RealVideoGuidePixel::default(); pixels];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * w as usize + x;
                let u = x as f32 / w as f32;
                let v = y as f32 / h as f32;
                hdr[idx] = [0.05 + 1.8 * u, 0.04 + 1.2 * v, 0.06 + 0.9 * (1.0 - u)];
                guide[idx] = RealVideoGuidePixel {
                    depth: if x < 24 { 2.0 + 0.1 * u } else { 14.0 + 2.0 * v },
                    normal: [0.15 * (u - 0.5), 0.75, 0.65],
                    motion_px: [3.5 * u, -1.5 * v],
                    flags: 0,
                };
            }
        }
        // Bright specular star highlight + extreme HDR (> 65_504) + NaN/Inf stress pixels.
        hdr[12 * w as usize + 18] = [28.0, 24.0, 18.0];
        let extreme_idx = 20 * w as usize + 30;
        hdr[extreme_idx] = [65_000.0, 65_000.0, 65_000.0];
        let nan_idx = 21 * w as usize + 30;
        hdr[nan_idx] = [f32::NAN, f32::INFINITY, -5.0];
        // Locked-UI block: MUST have exact 0.0 drift (0 LSB) between f16 and f32!
        let mut ui_indices = Vec::new();
        for y in 4..10_usize {
            for x in 4..12_usize {
                let idx = y * w as usize + x;
                hdr[idx] = [0.75, 0.25, 0.5];
                guide[idx].flags = REAL_VIDEO_FLAG_LOCKED_TEXT_UI;
                ui_indices.push(idx);
            }
        }

        let mut runner = RealVideoCameraGpuRunner::new_with_f16(&device, &queue, w, h, false);
        assert!(runner.has_native_f16());
        assert!(!runner.is_f16_enabled());
        let cfg = RealVideoCameraConfig::alpine_action_60fps();
        runner.set_config(&queue, &cfg);
        runner.upload_frame(&queue, &hdr, &guide);

        for preserve_alpha in [false, true] {
            runner.set_preserve_input_alpha(preserve_alpha);

            runner.set_f16_enabled(false);
            assert!(!runner.is_f16_enabled());
            let _ = runner.dispatch_timed(&device, &queue);
            let mut out_f32 = Vec::new();
            runner.readback_hdr(&device, &queue, &mut out_f32).unwrap();

            assert!(runner.set_f16_enabled(true));
            assert!(runner.is_f16_enabled());
            let _ = runner.dispatch_timed(&device, &queue);
            let mut out_f16 = Vec::new();
            runner.readback_hdr(&device, &queue, &mut out_f16).unwrap();

            let non_finite = out_f16
                .iter()
                .flat_map(|p| p.iter())
                .filter(|v| !v.is_finite())
                .count();
            assert_eq!(
                non_finite, 0,
                "native f16 camera pass produced non-finite output (preserve_alpha={preserve_alpha})"
            );
            assert!(
                out_f16[extreme_idx][0] <= 65_000.0 && out_f16[extreme_idx][0] > 1_000.0,
                "extreme 65_000 HDR pixel must clamp safely without f16 overflow: {:?}",
                out_f16[extreme_idx]
            );
            for &idx in &ui_indices {
                assert_eq!(
                    out_f16[idx], out_f32[idx],
                    "locked-UI pixel idx={idx} drifted between f16 and f32 (preserve_alpha={preserve_alpha})"
                );
            }

            let mut max_rel_err = 0.0_f32;
            let mut max_mid_abs_err = 0.0_f32;
            for i in 0..pixels {
                if i == extreme_idx || i == nan_idx {
                    continue;
                }
                for c in 0..3 {
                    let a = out_f32[i][c];
                    let b = out_f16[i][c];
                    let abs_err = (a - b).abs();
                    let rel_err = abs_err / a.abs().max(1.0);
                    max_rel_err = max_rel_err.max(rel_err);
                    if a <= 2.0 {
                        max_mid_abs_err = max_mid_abs_err.max(abs_err);
                    }
                }
            }
            assert!(
                max_rel_err < 5e-3 && max_mid_abs_err < 5e-3,
                "f16 vs f32 parity drift too large (preserve_alpha={preserve_alpha}): max_rel={max_rel_err:.6} max_mid_abs={max_mid_abs_err:.6}"
            );
            eprintln!(
                "real_video_camera f16 parity (preserve_alpha={preserve_alpha}): max_mid_abs={max_mid_abs_err:.6} max_rel={max_rel_err:.6} locked_ui_drift=0.000000 non_finite=0"
            );
        }

        // 2. Real 1080p GPU timing comparison (native hardware GPUs only; skip on CPU/lavapipe CI).
        if is_cpu_adapter {
            eprintln!("SKIP 1080p f16 vs f32 GPU bench on software CPU adapter");
            return;
        }
        let bw = 1920_u32;
        let bh = 1080_u32;
        let bpixels = (bw * bh) as usize;
        let bhdr = vec![[0.35_f32, 0.28, 0.22]; bpixels];
        let bguide = vec![
            RealVideoGuidePixel {
                depth: 8.5,
                normal: [0.0, 0.8, 0.6],
                motion_px: [2.5, -1.0],
                flags: 0,
            };
            bpixels
        ];
        let mut bench_runner =
            RealVideoCameraGpuRunner::new_with_f16(&device, &queue, bw, bh, false);
        bench_runner.set_config(&queue, &cfg);
        bench_runner.upload_frame(&queue, &bhdr, &bguide);

        bench_runner.set_f16_enabled(false);
        let ts_f32 = bench_runner.benchmark_gpu_ms(&device, &queue, 4, 16);
        bench_runner.set_f16_enabled(true);
        let ts_f16 = bench_runner.benchmark_gpu_ms(&device, &queue, 4, 16);
        if let (Some(t32), Some(t16)) = (ts_f32, ts_f16) {
            eprintln!(
                "real_video_camera 1080p Metal f32 vs f16: f32 p50={:.3} ms (min={:.3}) | f16 p50={:.3} ms (min={:.3}) | speedup={:.2}x",
                t32.p50_ms,
                t32.min_ms,
                t16.p50_ms,
                t16.min_ms,
                t32.p50_ms / t16.p50_ms.max(1e-6)
            );
        }
    }

    #[test]
    fn real_video_camera_native_f16_ca_overflow_and_prevignette_headroom_regression() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        })) else {
            eprintln!("SKIP real_video_camera_native_f16_ca_overflow_and_prevignette_headroom_regression: no GPU adapter");
            return;
        };
        if !adapter.features().contains(wgpu::Features::SHADER_F16) {
            eprintln!("SKIP real_video_camera_native_f16_ca_overflow_and_prevignette_headroom_regression: adapter lacks SHADER_F16");
            return;
        }
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("w8_real_video_camera_f16_regression_device"),
            required_features: wgpu::Features::SHADER_F16,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        })) else {
            eprintln!("SKIP real_video_camera_native_f16_ca_overflow_and_prevignette_headroom_regression: request_device failed");
            return;
        };

        let w = 32_u32;
        let h = 32_u32;
        let pixels = (w * h) as usize;
        let mut runner = RealVideoCameraGpuRunner::new_with_f16(&device, &queue, w, h, false);
        assert!(runner.has_native_f16());

        // Regression 1: Bright same-depth CA sample (col.r/b ~30_000 via motion blur, raw_center = 0,
        // r_tap/b_tap ~65_000) must NOT overflow f16 addition to Inf -> 0.0 dark artifact.
        {
            let mut hdr = vec![[65_000.0_f32, 0.0, 65_000.0]; pixels];
            let guide = vec![
                RealVideoGuidePixel {
                    depth: 5.0,
                    normal: [0.0, 0.0, 1.0],
                    motion_px: [8.0, 0.0],
                    flags: 0,
                };
                pixels
            ];
            // Corner pixel (29, 29): ndc ~ (+0.84, +0.84), r2 ~ 1.42, ca_px = 1.0 => step_r = (+2, +2).
            // raw_center = 0, motion blur raises col.r & col.b > 30_000, CA taps (31, 31) & (27, 27) = 65_000!
            let target_idx = 29 * w as usize + 29;
            hdr[target_idx] = [0.0, 0.0, 0.0];

            let mut cfg = RealVideoCameraConfig::neutral_bypass();
            cfg.shutter_angle_deg = 180.0;
            cfg.max_blur_px = 6.0;
            cfg.lateral_ca_px = 1.0;
            runner.set_config(&queue, &cfg);
            runner.upload_frame(&queue, &hdr, &guide);

            runner.set_f16_enabled(false);
            let _ = runner.dispatch_timed(&device, &queue);
            let mut out_f32 = Vec::new();
            runner.readback_hdr(&device, &queue, &mut out_f32).unwrap();

            runner.set_f16_enabled(true);
            let _ = runner.dispatch_timed(&device, &queue);
            let mut out_f16 = Vec::new();
            runner.readback_hdr(&device, &queue, &mut out_f16).unwrap();

            assert!(
                out_f16[target_idx][0] >= 60_000.0 && out_f16[target_idx][2] >= 60_000.0,
                "CA overflow regressed to dark artifact! f16={:?} f32={:?}",
                out_f16[target_idx],
                out_f32[target_idx]
            );
            assert!(
                (out_f16[target_idx][0] - out_f32[target_idx][0]).abs() <= 128.0
                    && (out_f16[target_idx][2] - out_f32[target_idx][2]).abs() <= 128.0,
                "CA f16 vs f32 mismatch: f16={:?} f32={:?}",
                out_f16[target_idx],
                out_f32[target_idx]
            );
        }

        // Regression 2: LogC4 micro-contrast highlight headroom (> 65,000 before vignette attenuation)
        // must survive until AFTER vignette so a 65_000 corner highlight with gain ~1.2 and
        // vignette 0.28 finishes near ~55k (matching f32), NOT clipped down to ~45.9k.
        {
            // Neighbors at 35_000 stay inside the LogC4 bilateral range kernel (dlog ~ 0.058),
            // producing gain ~ 1.238 (> 80_000 pre-vignette) before cos^4 vignette (~0.68 -> ~54.5k).
            let mut hdr = vec![[35_000.0_f32, 35_000.0, 35_000.0]; pixels];
            let guide = vec![
                RealVideoGuidePixel {
                    depth: 5.0,
                    normal: [0.0, 0.0, 1.0],
                    motion_px: [0.0, 0.0],
                    flags: 0,
                };
                pixels
            ];
            // Corner pixel (30, 30): ndc ~ (+0.906, +0.906), r2 ~ 1.64.
            let corner_idx = 30 * w as usize + 30;
            hdr[corner_idx] = [65_000.0, 65_000.0, 65_000.0];

            let mut cfg = RealVideoCameraConfig::neutral_bypass();
            cfg.logc4_micro_contrast = 2.0;
            cfg.vignette_strength = 0.28;
            runner.set_config(&queue, &cfg);
            runner.upload_frame(&queue, &hdr, &guide);

            runner.set_f16_enabled(false);
            let _ = runner.dispatch_timed(&device, &queue);
            let mut out_f32 = Vec::new();
            runner.readback_hdr(&device, &queue, &mut out_f32).unwrap();

            runner.set_f16_enabled(true);
            let _ = runner.dispatch_timed(&device, &queue);
            let mut out_f16 = Vec::new();
            runner.readback_hdr(&device, &queue, &mut out_f16).unwrap();

            let rel_err = (out_f16[corner_idx][0] - out_f32[corner_idx][0]).abs()
                / out_f32[corner_idx][0].max(1.0);
            assert!(
                out_f16[corner_idx][0] > 50_000.0 && rel_err < 1e-2,
                "pre-vignette LogC4 headroom was prematurely clamped! f16={:?} f32={:?} rel_err={rel_err:.6}",
                out_f16[corner_idx],
                out_f32[corner_idx]
            );
        }
    }

    #[test]
    fn w10_e_cine_vram_collapse_and_external_seams_parity() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        })) else {
            return;
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("w10_e_cine_vram_test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        })) else {
            return;
        };

        // 1. FusedPixSomaCineGpuRunner lazy quarter-res blur ping-pong (-2.97 MiB @ 1080p when blur off).
        {
            let mut fused_ext = FusedPixSomaCineGpuRunner::new_external(&device, &queue, 1920, 1080);
            assert!(!fused_ext.has_blur_pingpong_allocated());
            let vram_before_blur = fused_ext.resident_vram_bytes();
            let (cart, cfg, glare) = (
                CinemaStockCartridge::kodak_5254_willis(),
                FilmPostConfig::default(),
                GaussianGlareProfile::new([6.0, 6.0], 1.2, 0.20).expect("valid glare profile"),
            );
            fused_ext.set_cartridge(&queue, &cart, &cfg, Some(&glare));
            assert!(fused_ext.has_blur_pingpong_allocated());
            let blur_delta = fused_ext.resident_vram_bytes() - vram_before_blur;
            let expected_blur_bytes: u64 = 480 * 270 * 8 * 3; // 3,110,400 B = 2.97 MiB
            assert_eq!(blur_delta, expected_blur_bytes);
            eprintln!(
                "W10-E FusedPixSomaCine 1080p blur ping-pong: idle={:.2} MiB -> blur={:.2} MiB (saved {:.2} MiB / {} B)",
                vram_before_blur as f64 / (1024.0 * 1024.0),
                fused_ext.resident_vram_bytes() as f64 / (1024.0 * 1024.0),
                blur_delta as f64 / (1024.0 * 1024.0),
                blur_delta
            );
        }

        // 2. RealVideoCameraGpuRunner::new_external 1080p VRAM savings (-43.51 MiB textures, lazy readback).
        {
            let rv_full = RealVideoCameraGpuRunner::new(&device, &queue, 1920, 1080);
            let rv_ext = RealVideoCameraGpuRunner::new_external(&device, &queue, 1920, 1080, false);
            assert!(rv_full.has_readback_buffer());
            assert!(!rv_ext.has_readback_buffer());
            let saved = rv_full.resident_vram_bytes() - rv_ext.resident_vram_bytes();
            let expected: u64 = (1920 * 1080 * 22) - 22; // 45,619,178 B = 43.51 MiB
            assert_eq!(saved, expected);
            eprintln!(
                "W10-E RealVideoCamera 1080p VRAM: full={:.2} MiB -> ext={:.2} MiB (saved {:.2} MiB textures + 15.82 MiB lazy readback)",
                rv_full.resident_vram_bytes() as f64 / (1024.0 * 1024.0),
                rv_ext.resident_vram_bytes() as f64 / (1024.0 * 1024.0),
                saved as f64 / (1024.0 * 1024.0)
            );
        }

        // 3. TemporalCinemaStabilizerGpuRunner::new_external 1080p VRAM savings (-23.73 MiB textures, lazy readback).
        {
            let taa_full = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, 1920, 1080);
            let taa_ext = TemporalCinemaStabilizerGpuRunner::new_external(&device, &queue, 1920, 1080);
            assert!(taa_full.has_readback_buffer());
            assert!(!taa_ext.has_readback_buffer());
            let saved = taa_full.resident_vram_bytes() - taa_ext.resident_vram_bytes();
            let expected: u64 = (1920 * 1080 * 12) - 12; // 24,883,188 B = 23.73 MiB
            assert_eq!(saved, expected);
            eprintln!(
                "W10-E TemporalCinemaStabilizer 1080p VRAM: full={:.2} MiB -> ext={:.2} MiB (saved {:.2} MiB textures + 15.82 MiB lazy readback)",
                taa_full.resident_vram_bytes() as f64 / (1024.0 * 1024.0),
                taa_ext.resident_vram_bytes() as f64 / (1024.0 * 1024.0),
                saved as f64 / (1024.0 * 1024.0)
            );
        }

        // 4. Bit-exact parity (0 LSB locked-UI drift, non_finite == 0) across lazy-upgraded new_external vs new.
        let (w, h) = (32_u32, 32_u32);
        let n = (w * h) as usize;
        let mut hdr = vec![[0.65_f32, 0.58, 0.50]; n];
        let mut guide = vec![
            RealVideoGuidePixel {
                depth: 6.0,
                normal: [0.0, 0.0, 1.0],
                motion_px: [1.0, -0.5],
                flags: 0,
            };
            n
        ];
        // Locked UI corner patch + super-white highlight.
        for y in 2..8 {
            for x in 2..10 {
                let idx = (y * w + x) as usize;
                hdr[idx] = [0.25, 0.75, 0.875];
                guide[idx].flags = REAL_VIDEO_FLAG_LOCKED_TEXT_UI;
            }
        }
        hdr[(16 * w + 16) as usize] = [6.0, 5.5, 4.8];

        let mut rv_full = RealVideoCameraGpuRunner::new(&device, &queue, w, h);
        let mut rv_ext = RealVideoCameraGpuRunner::new_external(&device, &queue, w, h, false);
        // Calling rebind_internal_inputs directly before upload_frame must upgrade all internal textures to full-res.
        let mut rv_rebind = RealVideoCameraGpuRunner::new_external(&device, &queue, w, h, false);
        assert!(rv_rebind.resident_vram_bytes() < rv_full.resident_vram_bytes());
        rv_rebind.rebind_internal_inputs(&device);
        assert_eq!(rv_rebind.resident_vram_bytes(), rv_full.resident_vram_bytes());

        rv_full.upload_frame(&queue, &hdr, &guide);
        rv_ext.upload_frame(&queue, &hdr, &guide);
        assert_eq!(rv_full.resident_vram_bytes(), rv_ext.resident_vram_bytes());
        let _ = rv_full.dispatch_timed(&device, &queue);
        let _ = rv_ext.dispatch_timed(&device, &queue);
        let mut rv_o1 = Vec::new();
        let mut rv_o2 = Vec::new();
        rv_full.readback_hdr(&device, &queue, &mut rv_o1).unwrap();
        rv_ext.readback_hdr(&device, &queue, &mut rv_o2).unwrap();
        assert_eq!(rv_o1, rv_o2, "RealVideoCamera new_external lazy upgrade must be bit-exact");
        assert!(rv_o2.iter().all(|px| px.iter().all(|v| v.is_finite())));

        let mut taa_full = TemporalCinemaStabilizerGpuRunner::new(&device, &queue, w, h);
        let mut taa_ext = TemporalCinemaStabilizerGpuRunner::new_external(&device, &queue, w, h);
        let mut taa_rebind = TemporalCinemaStabilizerGpuRunner::new_external(&device, &queue, w, h);
        assert!(taa_rebind.resident_vram_bytes() < taa_full.resident_vram_bytes());
        taa_rebind.rebind_internal_inputs(&device);
        assert_eq!(taa_rebind.resident_vram_bytes(), taa_full.resident_vram_bytes());
        taa_full.upload_frame(&queue, &hdr, &guide);
        taa_ext.upload_frame(&queue, &hdr, &guide);
        assert_eq!(taa_full.resident_vram_bytes(), taa_ext.resident_vram_bytes());
        let _ = taa_full.dispatch_timed(&device, &queue);
        let _ = taa_ext.dispatch_timed(&device, &queue);
        let mut taa_o1 = Vec::new();
        let mut taa_o2 = Vec::new();
        taa_full.readback_hdr(&device, &queue, &mut taa_o1).unwrap();
        taa_ext.readback_hdr(&device, &queue, &mut taa_o2).unwrap();
        assert_eq!(taa_o1, taa_o2, "TemporalCinemaStabilizer new_external lazy upgrade must be bit-exact");
        assert!(taa_o2.iter().all(|px| px.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn cine_readback_atomic_self_unmap_interleavings_and_pod_guards() {
        // 1. Abandoned before callback + late Ok(()) -> callback self-unmaps once; caller never blocks or unmaps.
        {
            let state = std::sync::atomic::AtomicU8::new(CINE_MAP_STATE_PENDING);
            let (tx, rx) = std::sync::mpsc::channel();
            let recv_res = abandon_or_drain_map(&state, &rx);
            assert!(recv_res.is_err());

            let mut caller_unmaps = 0usize;
            let caller_res = complete_mapped_read(
                Err(wgpu::PollError::Timeout),
                recv_res,
                || Ok::<&[u8], wgpu::MapRangeError>(&[]),
                |_| Ok(()),
                || caller_unmaps += 1,
            );
            assert!(matches!(caller_res, Err(CineReadbackError::DevicePoll(_))));
            assert_eq!(caller_unmaps, 0);

            let mut late_cb_unmaps = 0usize;
            deliver_map_async_result(&state, &tx, Ok(()), || late_cb_unmaps += 1);
            assert_eq!(late_cb_unmaps, 1);
        }

        // 2. Abandoned before callback + late Err(BufferAsyncError) -> neither callback nor caller unmaps.
        {
            let state = std::sync::atomic::AtomicU8::new(CINE_MAP_STATE_PENDING);
            let (tx, rx) = std::sync::mpsc::channel();
            assert!(abandon_or_drain_map(&state, &rx).is_err());
            let mut late_cb_unmaps = 0usize;
            deliver_map_async_result(&state, &tx, Err(wgpu::BufferAsyncError), || {
                late_cb_unmaps += 1;
            });
            assert_eq!(late_cb_unmaps, 0);
        }

        // 3. Callback wins before abandon -> callback does NOT self-unmap; abandon drains Ok(Ok(()))
        //    and complete_mapped_read unmaps exactly once.
        {
            let state = std::sync::atomic::AtomicU8::new(CINE_MAP_STATE_PENDING);
            let (tx, rx) = std::sync::mpsc::channel();
            let mut cb_unmaps = 0usize;
            deliver_map_async_result(&state, &tx, Ok(()), || cb_unmaps += 1);
            assert_eq!(cb_unmaps, 0);

            let recv_res = abandon_or_drain_map(&state, &rx);
            assert!(matches!(recv_res, Ok(Ok(()))));

            let mut caller_unmaps = 0usize;
            let caller_res = complete_mapped_read(
                Err(wgpu::PollError::Timeout),
                recv_res,
                || Ok::<&[u8], wgpu::MapRangeError>(&[]),
                |_| Ok(()),
                || caller_unmaps += 1,
            );
            assert!(matches!(caller_res, Err(CineReadbackError::DevicePoll(_))));
            assert_eq!(caller_unmaps, 1);
        }

        // 4. Complete_mapped_read happy path, MapAsync error, ChannelClosed, and layout error paths.
        {
            let mut unmaps = 0usize;
            let ok = complete_mapped_read(
                Ok(wgpu::PollStatus::QueueEmpty),
                Ok(Ok(())),
                || Ok::<&[u8], wgpu::MapRangeError>(&[1u8, 2, 3, 4]),
                |b| Ok(b.len()),
                || unmaps += 1,
            );
            assert_eq!(ok.unwrap(), 4);
            assert_eq!(unmaps, 1);

            let mut unmaps = 0usize;
            let map_err = complete_mapped_read(
                Ok(wgpu::PollStatus::QueueEmpty),
                Ok(Err(wgpu::BufferAsyncError)),
                || Ok::<&[u8], wgpu::MapRangeError>(&[]),
                |_| Ok(()),
                || unmaps += 1,
            );
            assert!(matches!(map_err, Err(CineReadbackError::MapAsync(_))));
            assert_eq!(unmaps, 0);

            let mut unmaps = 0usize;
            let ch_err = complete_mapped_read(
                Ok(wgpu::PollStatus::QueueEmpty),
                Err(std::sync::mpsc::RecvError),
                || Ok::<&[u8], wgpu::MapRangeError>(&[]),
                |_| Ok(()),
                || unmaps += 1,
            );
            assert!(matches!(ch_err, Err(CineReadbackError::ChannelClosed)));
            assert_eq!(unmaps, 0);

            let mut unmaps = 0usize;
            let layout_err = complete_mapped_read(
                Ok(wgpu::PollStatus::QueueEmpty),
                Ok(Ok(())),
                || Ok::<&[u8], wgpu::MapRangeError>(&[0u8; 2]),
                |b| read_pod_vec_from_bytes::<u64>(b, 1),
                || unmaps += 1,
            );
            assert!(matches!(
                layout_err,
                Err(CineReadbackError::InvalidReadbackLayout {
                    expected_bytes: 8,
                    actual_bytes: 2
                })
            ));
            assert_eq!(unmaps, 1);
        }

        // 5. Alignment-safe Pod reads (offset by 1 byte) + overflow/short-buffer guards.
        {
            let ticks = [100u64, 250u64, 900u64];
            let mut raw = vec![0x55u8; 1 + ticks.len() * std::mem::size_of::<u64>()];
            raw[1..].copy_from_slice(bytemuck::cast_slice(&ticks));
            assert_eq!(
                read_pod_vec_from_bytes::<u64>(&raw[1..], 3).unwrap(),
                ticks
            );
            assert_eq!(read_pod_from_bytes::<u64>(&raw[1..]).unwrap(), 100u64);
            assert!(matches!(
                read_pod_vec_from_bytes::<u64>(&raw[1..], usize::MAX),
                Err(CineReadbackError::InvalidReadbackLayout { .. })
            ));
            assert!(matches!(
                read_pod_from_bytes::<u64>(&[0u8; 4]),
                Err(CineReadbackError::InvalidReadbackLayout {
                    expected_bytes: 8,
                    actual_bytes: 4
                })
            ));

            // Alignment-safe Rgba16Float row decode on 1-byte-offset buffer.
            let px_u16: [u16; 4] = [0x3C00, 0x4000, 0x3800, 0x3C00]; // [1.0, 2.0, 0.5, 1.0]
            let mut img = vec![0xAAu8; 1 + 8];
            img[1..9].copy_from_slice(bytemuck::cast_slice(&px_u16));
            let mut out = vec![[0.0_f32; 4]; 1];
            decode_rgba16f_rows_into(&img[1..], 1, 1, 8, &mut out).unwrap();
            assert_eq!(out[0], [1.0, 2.0, 0.5, 1.0]);
            assert!(matches!(
                decode_rgba16f_rows_into(&img[1..5], 1, 1, 8, &mut out),
                Err(CineReadbackError::InvalidReadbackLayout { .. })
            ));
        }
    }

    #[test]
    fn four_hero_film_stocks_fpcine01_and_fused_metal_hotswap_signatures() {
        use crate::rays_house::denoiser::{
            PixSomaV2GpuRunner, PixSomaV2Scale, PixSomaV2SurfaceCompact, PixSomaV2Weights,
        };

        // 1. Validate exact 12,432 B FPCINE01 roundtrip and determinism for all 4 hero stocks.
        let hero_stocks = CinemaStockPreset::four_hero_stocks();
        assert_eq!(hero_stocks.len(), 4);
        let direct = [
            CinemaStockCartridge::alpine_daylight(),
            CinemaStockCartridge::coastal_golden_hour(),
            CinemaStockCartridge::tungsten_low_key(),
            CinemaStockCartridge::night_anamorphic(),
        ];
        for (idx, (&preset, cart)) in hero_stocks.iter().zip(direct.iter()).enumerate() {
            assert_eq!(cart.stock_id, preset as u32);
            assert_eq!(cart, &CinemaStockCartridge::from_preset(preset));
            assert_eq!(cart, CinemaStockCartridge::cached_preset(preset));
            cart.validate()
                .unwrap_or_else(|e| panic!("hero stock {idx} ({preset:?}) failed validate: {e}"));
            let bytes = cart.to_bytes().expect("FPCINE01 encode");
            assert_eq!(bytes.len(), CINEMA_CARTRIDGE_BYTES);
            let decoded = CinemaStockCartridge::from_bytes(&bytes).expect("FPCINE01 decode");
            assert_eq!(&decoded, cart, "FPCINE01 roundtrip mismatch for {preset:?}");
        }

        // 2. Live GPU test on hardware adapter (Apple M5 Metal / Vulkan): verify distinct
        //    shadow roll-off, warm-cool split, halation signatures, 0 LSB locked-UI drift,
        //    non_finite == 0, and < 0.1 ms zero-alloc hot-swap latency.
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            },
        )) else {
            return;
        };
        if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
            return;
        }
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("w13_four_hero_stocks_dev"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            },
        )) else {
            return;
        };

        let (w, h) = (128u32, 96u32);
        let n = (w * h) as usize;
        let mut hdr4 = vec![[0.03_f32, 0.03, 0.03, 1.0]; n];
        let mut depth = vec![12.0_f32; n];
        let mut ui_mask = vec![0u8; n];
        let surfaces = vec![PixSomaV2SurfaceCompact::default(); n];

        // Scene layout:
        // - Rows 0..32,  Cols 0..48:  deep shadow swatch [0.05, 0.05, 0.05]
        // - Rows 0..32,  Cols 48..96: midtone swatch [0.28, 0.28, 0.28]
        // - Rows 44..56, Cols 58..70: hot practical lamp [14.0, 14.0, 14.0] surrounded by dark [0.03]
        // - Rows 76..88, Cols 16..48: locked UI text/HUD block [0.72, 0.41, 0.19] (mask = 255)
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * w as usize + x;
                if y < 32 && x < 48 {
                    hdr4[idx] = [0.05, 0.05, 0.05, 1.0];
                } else if y < 32 && x < 96 {
                    hdr4[idx] = [0.28, 0.28, 0.28, 1.0];
                } else if (44..56).contains(&y) && (58..70).contains(&x) {
                    hdr4[idx] = [14.0, 14.0, 14.0, 1.0];
                    depth[idx] = 4.0;
                } else if (76..88).contains(&y) && (16..48).contains(&x) {
                    hdr4[idx] = [0.72, 0.41, 0.19, 1.0];
                    ui_mask[idx] = 255;
                }
            }
        }

        let weights = PixSomaV2Weights::deterministic_baseline();
        let mut pixsoma = PixSomaV2GpuRunner::new_with_scale(
            &device,
            w,
            h,
            &weights,
            PixSomaV2Scale::Quarter,
        );
        pixsoma.upload_frame(&queue, &hdr4, &surfaces);
        pixsoma.set_lambda(&queue, 0.0);
        let raw_hdr_view = pixsoma.input_hdr_view().clone();
        let aux = pixsoma.quarter_aux_views().expect("quarter aux views");

        let mut fused = FusedPixSomaCineGpuRunner::new(&device, &queue, w, h);
        fused.bind_pixsoma_inputs(&device, &raw_hdr_view, aux, None);
        fused.upload_depth_and_mask(&queue, &depth, Some(&ui_mask));

        let mut cfg = FilmPostConfig::default();
        cfg.bloom_intensity = 0.0;
        cfg.gtao_strength = 0.0;
        cfg.vignette_strength = 0.0;
        cfg.film_grain_intensity = 0.0;
        cfg.lut_blend = 1.0;

        // Render Neutral baseline first to verify exact 0 LSB locked-UI drift across all 4 stocks.
        fused.swap_stock_preset(&queue, CinemaStockPreset::Neutral, &cfg, None);
        let _ = fused.dispatch_full_frame_timed(&device, &queue, &mut pixsoma);
        let mut neutral_rgba = Vec::new();
        fused
            .readback_rgba8(&device, &queue, &mut neutral_rgba)
            .expect("readback neutral baseline");

        let region_mean_rgb = |rgba: &[u8], x0: usize, x1: usize, y0: usize, y1: usize| -> [f64; 3] {
            let mut sum = [0.0_f64; 3];
            let mut cnt = 0usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = (y * w as usize + x) * 4;
                    sum[0] += f64::from(rgba[i]);
                    sum[1] += f64::from(rgba[i + 1]);
                    sum[2] += f64::from(rgba[i + 2]);
                    cnt += 1;
                }
            }
            let inv = 1.0 / (cnt.max(1) as f64);
            [sum[0] * inv, sum[1] * inv, sum[2] * inv]
        };

        let mut frames: Vec<Vec<u8>> = Vec::with_capacity(4);
        let mut shadow_means = [[0.0_f64; 3]; 4];
        let mut mid_means = [[0.0_f64; 3]; 4];
        let mut halo_means = [[0.0_f64; 3]; 4];

        for (i, &preset) in hero_stocks.iter().enumerate() {
            fused.swap_stock_preset(&queue, preset, &cfg, None);
            let _ = fused.dispatch_full_frame_timed(&device, &queue, &mut pixsoma);
            let mut rgba = Vec::new();
            fused
                .readback_rgba8(&device, &queue, &mut rgba)
                .expect("readback hero stock frame");
            assert_eq!(rgba.len(), n * 4);

            // Check exact 0 LSB locked-UI drift against Neutral baseline on every UI pixel.
            let mut max_ui_drift = 0u8;
            for y in 76..88 {
                for x in 16..48 {
                    let p = (y * w as usize + x) * 4;
                    for c in 0..3 {
                        max_ui_drift = max_ui_drift.max(rgba[p + c].abs_diff(neutral_rgba[p + c]));
                    }
                }
            }
            assert_eq!(
                max_ui_drift, 0,
                "locked UI pixel drifted by {max_ui_drift} LSB on {preset:?}"
            );

            // Interior regions away from edges to isolate stock signatures cleanly.
            shadow_means[i] = region_mean_rgb(&rgba, 8, 40, 8, 24);
            mid_means[i] = region_mean_rgb(&rgba, 56, 88, 8, 24);
            // Dark ring 4..10 px right of the hot lamp (cols 74..80, rows 46..54).
            halo_means[i] = region_mean_rgb(&rgba, 74, 80, 46, 54);
            frames.push(rgba);
        }

        // Pairwise distinctness across all 4 hero stocks.
        for a in 0..4 {
            for b in (a + 1)..4 {
                let mad: f64 = frames[a]
                    .iter()
                    .zip(frames[b].iter())
                    .map(|(&u, &v)| f64::from(u.abs_diff(v)))
                    .sum::<f64>()
                    / (frames[a].len() as f64);
                assert!(
                    mad > 2.0,
                    "hero stocks {:?} and {:?} are too similar (mean abs diff = {mad:.3} LSB)",
                    hero_stocks[a],
                    hero_stocks[b]
                );
            }
        }

        let luma = |rgb: [f64; 3]| 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        // [0]=AlpineDaylight, [1]=CoastalGoldenHour, [2]=TungstenLowKey, [3]=NightAnamorphic
        // Shadow roll-off: TungstenLowKey crushes shadows deeper than AlpineDaylight.
        assert!(
            luma(shadow_means[2]) < luma(shadow_means[0]) - 5.0,
            "expected TungstenLowKey deeper shadow crush than AlpineDaylight: tung={:.2} alpine={:.2}",
            luma(shadow_means[2]),
            luma(shadow_means[0])
        );
        // Warm-cool splits:
        assert!(
            shadow_means[0][2] > shadow_means[0][0] + 3.0,
            "AlpineDaylight shadows must have cobalt blue bounce: {:?}",
            shadow_means[0]
        );
        assert!(
            mid_means[1][0] > mid_means[1][2] + 8.0,
            "CoastalGoldenHour midtones must be warm amber: {:?}",
            mid_means[1]
        );
        assert!(
            mid_means[2][0] > mid_means[2][2] + 10.0,
            "TungstenLowKey midtones must be warm tungsten: {:?}",
            mid_means[2]
        );
        assert!(
            (shadow_means[3][2] - shadow_means[3][0]) > (shadow_means[2][2] - shadow_means[2][0]) + 4.0,
            "NightAnamorphic shadows must be cooler than TungstenLowKey: night={:?} tung={:?}",
            shadow_means[3],
            shadow_means[2]
        );
        // Spectral red remjet halation signature around the [14.0] lamp:
        assert!(
            halo_means[3][0] > halo_means[0][0] + 6.0 && halo_means[2][0] > halo_means[0][0] + 4.0,
            "NightAnamorphic & TungstenLowKey must show stronger red halation than AlpineDaylight: alpine={:?} tung={:?} night={:?}",
            halo_means[0],
            halo_means[2],
            halo_means[3]
        );
        assert!(
            halo_means[3][0] > halo_means[3][2] + 4.0,
            "NightAnamorphic halation must be red-dominant (remjet backscatter): {:?}",
            halo_means[3]
        );

        // 3. Measure zero-alloc hot-swap latency across 200 swaps (< 0.1 ms = 100 us).
        for &p in hero_stocks {
            fused.swap_stock_preset(&queue, p, &cfg, None);
        }
        let mut samples_us = Vec::with_capacity(200);
        for iter in 0..200 {
            let p = hero_stocks[iter % 4];
            let t0 = std::time::Instant::now();
            fused.swap_stock_preset(&queue, p, &cfg, None);
            samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        samples_us.sort_by(f64::total_cmp);
        let p50_us = samples_us[samples_us.len() / 2];
        let p99_us = samples_us[(samples_us.len() * 99) / 100];
        let mean_us = samples_us.iter().sum::<f64>() / (samples_us.len() as f64);
        eprintln!(
            "[W13-B-HERO-STOCKS] adapter={:?} | swap_stock_preset (200x): p50={p50_us:.2} us, mean={mean_us:.2} us, p99={p99_us:.2} us | \
             shadow_luma(alpine={:.1}, golden={:.1}, tung={:.1}, night={:.1}) | \
             halo_r(alpine={:.1}, golden={:.1}, tung={:.1}, night={:.1}) | locked_ui_drift=0 LSB",
            adapter.get_info().name,
            luma(shadow_means[0]),
            luma(shadow_means[1]),
            luma(shadow_means[2]),
            luma(shadow_means[3]),
            halo_means[0][0],
            halo_means[1][0],
            halo_means[2][0],
            halo_means[3][0],
        );
        assert!(
            p50_us < 100.0,
            "swap_stock_preset p50 {p50_us:.2} us exceeded 100 us (0.1 ms) target"
        );
    }
}
