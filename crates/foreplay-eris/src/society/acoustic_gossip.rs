// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Moonshot 4 — **Acoustic Gossip Bridge** (`TownMedia` → zero-alloc voice packet).
//!
//! Matches `foreplay-audio::VoiceEffort::range_m()` (`Whisper=8 m`,
//! `Conversational=45 m`, `Shouting=90 m`, `Sung=80 m`) with zero cross-crate
//! dependency, zero heap allocs, UTF-8 safe headline bytes, canonical `0..=14`
//! viseme hints, and `barge_in` suppressed for debunked negative alerts.

use super::media::{ActiveMeme, MemeKind};

/// Zero-alloc voice packet sized for direct handoff to `VoiceStreamPool` / `NpcVoice`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticBroadcast {
    pub meme_id: u32,
    pub town: u16,
    /// `0=Whisper (8 m), 1=Conversational (45 m), 2=Shouting (90 m), 3=Sung (80 m)`.
    pub effort_code: u8,
    /// `true` when non-debunked breaking news/alerts should call `VoiceStreamPool::barge_in`.
    pub barge_in: bool,
    /// Audible reach in metres matching `foreplay-audio::VoiceEffort`.
    pub range_m: f32,
    pub headline_bytes: [u8; 96],
    pub headline_len: u8,
    /// Deterministic `0..=14` mouth-animation starter hints for instant lip-lock.
    pub viseme_hints: [u8; 8],
}

impl AcousticBroadcast {
    /// Builds a zero-alloc voice packet from an [`ActiveMeme`].
    #[must_use]
    pub fn from_meme(m: &ActiveMeme) -> Self {
        let live_urgent = m.kind.is_interrupt() && m.sentiment.is_finite() && m.sentiment >= 0.0;
        let (effort_code, barge_in, range_m) = match m.kind {
            MemeKind::News | MemeKind::TrafficAlert | MemeKind::SupplyAlert => {
                (2, live_urgent, 90.0)
            }
            MemeKind::Rumor => (0, false, 8.0),
            MemeKind::ProductAd | MemeKind::Cultural => (1, false, 45.0),
        };
        let mut headline_bytes = [0u8; 96];
        let mut end = m.headline.len().min(96);
        while end > 0 && !m.headline.is_char_boundary(end) {
            end -= 1;
        }
        headline_bytes[..end].copy_from_slice(&m.headline.as_bytes()[..end]);
        let viseme_hints = ascii_viseme_hints(&headline_bytes[..end]);
        Self {
            meme_id: m.id,
            town: m.town,
            effort_code,
            barge_in,
            range_m,
            headline_bytes,
            headline_len: end as u8,
            viseme_hints,
        }
    }

    /// Valid UTF-8 headline view (clamped against mutated `headline_len > 96`).
    #[must_use]
    pub fn headline(&self) -> &str {
        let mut len = usize::from(self.headline_len).min(self.headline_bytes.len());
        while len > 0 && std::str::from_utf8(&self.headline_bytes[..len]).is_err() {
            len -= 1;
        }
        std::str::from_utf8(&self.headline_bytes[..len]).unwrap_or("")
    }
}

/// Maps up to 8 headline letters to valid canonical `0..=14` Foreplay viseme IDs.
fn ascii_viseme_hints(bytes: &[u8]) -> [u8; 8] {
    let mut out = [0u8; 8];
    let mut n = 0usize;
    for &raw in bytes {
        if n >= 8 {
            break;
        }
        let b = raw.to_ascii_lowercase();
        let id = match b {
            b'p' | b'b' | b'm' => 1,
            b'f' | b'v' => 2,
            b't' | b'd' | b'l' => 4,
            b'k' | b'g' | b'h' => 5,
            b'c' | b'j' => 6,
            b's' | b'z' => 7,
            b'n' => 8,
            b'r' | b'w' => 9,
            b'a' => 10,
            b'e' | b'y' => 11,
            b'i' => 12,
            b'o' => 13,
            b'u' => 14,
            _ => continue,
        };
        out[n] = id;
        n += 1;
    }
    out
}
