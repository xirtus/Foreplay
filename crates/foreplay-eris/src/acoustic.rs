//! Closed-loop inverse-square acoustic perception driven by rendered `db_spl`.
//!
//! Pure physics with no magic distance constants: sound level falls off by
//! `20 * log10(distance_m.max(1.0))` (inverse-square law in dB), loses
//! [`WALL_OCCLUSION_DB`] across an occluded line of sight, and competes against
//! the local ambient noise floor (`crowd_ambient_db`).

use crate::cast::Who;

/// Soft whisper measured at 1 metre (dB SPL).
pub const WHISPER_DB_SPL: f32 = 40.0;
/// Normal conversational speech measured at 1 metre (dB SPL).
pub const CONVERSATION_DB_SPL: f32 = 62.0;
/// Sung vocal line measured at 1 metre (dB SPL).
pub const SUNG_DB_SPL: f32 = 78.0;
/// Full shout measured at 1 metre (dB SPL).
pub const SHOUT_DB_SPL: f32 = 88.0;
/// Quiet outdoor/town ambient noise floor (dB SPL).
pub const DEFAULT_AMBIENT_DB: f32 = 38.0;
/// Typical closed wall or door transmission loss (dB).
pub const WALL_OCCLUSION_DB: f32 = 18.0;

/// SNR (dB above ambient) at which a sound reaches full perceptual audibility.
pub const FULL_AUDIBILITY_SNR_DB: f32 = 24.0;
/// Minimum audibility required to update a listener's `heard` memory and alert them.
pub const ALERT_AUDIBILITY_THRESHOLD: f32 = 0.35;
/// Upper clamp for [`hearing_range_m`] in metres.
pub const MAX_HEARING_RANGE_M: f32 = 250.0;

/// Acoustic perception outcome for a single listener.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeardSound {
    pub listener: Who,
    pub audibility: f32,
    pub snr_db: f32,
    pub occluded: bool,
}

/// Effective signal-to-noise ratio (dB above `crowd_ambient_db`) at `distance_m`.
///
/// Uses the exact inverse-square attenuation law `20 * log10(d.max(1.0))` minus
/// [`WALL_OCCLUSION_DB`] when `occluded`. Returns `f32::NEG_INFINITY` for any
/// non-finite input so callers never propagate `NaN` or `+inf`.
#[inline]
#[must_use]
pub fn db_at_distance(
    source_db_1m: f32,
    distance_m: f32,
    occluded: bool,
    crowd_ambient_db: f32,
) -> f32 {
    if !source_db_1m.is_finite() || !distance_m.is_finite() || !crowd_ambient_db.is_finite() {
        return f32::NEG_INFINITY;
    }
    let loss = if occluded { WALL_OCCLUSION_DB } else { 0.0 };
    let d = distance_m.max(1.0);
    source_db_1m - 20.0 * d.log10() - loss - crowd_ambient_db
}

/// Smooth perceptual audibility in `[0.0, 1.0]`.
///
/// Maps `snr_db <= 0.0` (or non-finite inputs) to `0.0`,
/// `snr_db >= 24.0` to `1.0`, and uses cubic smoothstep in between.
#[inline]
#[must_use]
pub fn audibility(
    source_db_1m: f32,
    distance_m: f32,
    occluded: bool,
    crowd_ambient_db: f32,
) -> f32 {
    let snr = db_at_distance(source_db_1m, distance_m, occluded, crowd_ambient_db);
    if !snr.is_finite() || snr <= 0.0 {
        return 0.0;
    }
    if snr >= FULL_AUDIBILITY_SNR_DB {
        return 1.0;
    }
    let t = snr / FULL_AUDIBILITY_SNR_DB;
    t * t * (3.0 - 2.0 * t)
}

/// Exact inverse-square distance (metres) where SNR hits `0 dB`.
///
/// Returns `0.0` for non-finite inputs or sources already at/below ambient, and
/// clamps to `[0.0, MAX_HEARING_RANGE_M]`.
#[inline]
#[must_use]
pub fn hearing_range_m(source_db_1m: f32, occluded: bool, crowd_ambient_db: f32) -> f32 {
    if !source_db_1m.is_finite() || !crowd_ambient_db.is_finite() {
        return 0.0;
    }
    let loss = if occluded { WALL_OCCLUSION_DB } else { 0.0 };
    let margin = source_db_1m - loss - crowd_ambient_db;
    if margin <= 0.0 {
        return 0.0;
    }
    10.0_f32.powf(margin / 20.0).clamp(0.0, MAX_HEARING_RANGE_M)
}
