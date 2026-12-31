// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! `O(32)` **per-town** memetics, radio/TV/ad broadcasts, and diegetic phone feed.
//!
//! **Zero bytes are added to `living::Person`.** Every town/quarter holds at
//! most [`MAX_ACTIVE_MEMES`] active entries; breaking alerts (`News`,
//! `TrafficAlert`, `SupplyAlert`) can **never** be evicted by rumors or ads.

use std::collections::BTreeMap;

/// Hard per-town cap so media scales with number of towns, never population.
pub const MAX_ACTIVE_MEMES: usize = 32;

/// Media channel carrying a meme or alert.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OutletKind {
    Radio,
    Tv,
    Ad,
    Eristagram,
    Newspaper,
}

/// Content class — breaking alerts always preempt rumors/ads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemeKind {
    News,
    TrafficAlert,
    SupplyAlert,
    ProductAd,
    Rumor,
    Cultural,
}

impl MemeKind {
    #[must_use]
    pub const fn is_interrupt(self) -> bool {
        matches!(self, Self::News | Self::TrafficAlert | Self::SupplyAlert)
    }
}

/// Compact 8-byte reaction profile derived from any resident's `Id` + town.
/// Never stored on `living::Person`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PersonaTraits {
    pub skepticism: u8,
    pub social: u8,
    pub status: u8,
    pub impulsive: u8,
    pub town: u16,
    pub salt: u16,
}

impl PersonaTraits {
    /// Deterministically derives an 8-byte reaction profile from `(resident_id, town)`.
    #[must_use]
    pub fn from_resident(id: u32, town: u16) -> Self {
        let mut h = u64::from(id).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ u64::from(town).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        Self {
            skepticism: (h & 0xFF) as u8,
            social: ((h >> 8) & 0xFF) as u8,
            status: ((h >> 16) & 0xFF) as u8,
            impulsive: ((h >> 24) & 0xFF) as u8,
            town,
            salt: ((h >> 32) & 0xFFFF) as u16,
        }
    }
}

/// One active town-level broadcast, rumor, ad, or breaking alert.
#[derive(Clone, Debug, PartialEq)]
pub struct ActiveMeme {
    pub id: u32,
    pub town: u16,
    pub kind: MemeKind,
    pub outlet: OutletKind,
    /// Associated road edge (`u32::MAX` if town-wide).
    pub edge: u32,
    pub freshness: f32,
    pub exposures: u32,
    /// Exposure fatigue component in `[0.0, 1.0]`.
    pub fatigue: f32,
    /// Empirical contradiction / cringe backlash component in `[0.0, 1.15]`.
    pub backlash: f32,
    /// Net audience sentiment in `[-1.0, 1.0]`.
    pub sentiment: f32,
    /// Reality check error in `[0.0, 1.0]`.
    pub contradiction: f32,
    /// Short diegetic headline (UTF-8 safe, <= 96 bytes).
    pub headline: String,
    /// Parent meme ID when mutated (never self-referential).
    pub mutated_from: Option<u32>,
}

/// Read-only card ready for a diegetic in-game phone feed (`Eristagram`/alerts).
#[derive(Clone, Debug, PartialEq)]
pub struct PhoneFeedCard {
    pub meme_id: u32,
    pub kind: MemeKind,
    pub outlet: OutletKind,
    pub urgent: bool,
    pub sentiment: f32,
    pub headline: String,
}

/// Outcome of one resident reading/hearing an [`ActiveMeme`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MemeReaction {
    pub meme_id: u32,
    pub affinity: f32,
    pub adopted: bool,
    pub flipped_negative: bool,
}

/// Per-town bounded memetics engine (`<= MAX_ACTIVE_MEMES` per town).
#[derive(Clone, Debug)]
pub struct TownMedia {
    next_id: u32,
    by_town: BTreeMap<u16, Vec<ActiveMeme>>,
}

impl Default for TownMedia {
    fn default() -> Self {
        Self::new()
    }
}

impl TownMedia {
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_id: 1,
            by_town: BTreeMap::new(),
        }
    }

    #[must_use]
    pub const fn next_id(&self) -> u32 {
        self.next_id
    }

    /// Active memes for `town`, ordered by `(is_interrupt, freshness, id)` descending.
    #[must_use]
    pub fn active_in(&self, town: u16) -> &[ActiveMeme] {
        self.by_town.get(&town).map_or(&[], Vec::as_slice)
    }

    /// Total active memes across all towns.
    #[must_use]
    pub fn total_active(&self) -> usize {
        self.by_town.values().map(Vec::len).sum()
    }

    /// Number of live, non-debunked breaking alerts (`barge_in`) active in `town`.
    ///
    /// Matches the exact interrupt predicate: `kind.is_interrupt()`, finite
    /// `sentiment`, and `sentiment >= 0.0`.
    #[must_use]
    pub fn barge_in_count(&self, town: u16) -> usize {
        self.active_in(town)
            .iter()
            .filter(|m| m.kind.is_interrupt() && m.sentiment.is_finite() && m.sentiment >= 0.0)
            .count()
    }

    /// Iterates every town bucket in deterministic `town` order.
    pub fn towns(&self) -> impl Iterator<Item = (u16, &[ActiveMeme])> {
        self.by_town.iter().map(|(&t, v)| (t, v.as_slice()))
    }

    /// Broadcasts a new meme/alert into `town`.
    ///
    /// Returns `Some(id)` when stored/coalesced, or `None` if all
    /// [`MAX_ACTIVE_MEMES`] slots in `town` are occupied by breaking interrupts
    /// and the incoming entry is non-interrupt (rumors never evict alerts).
    pub fn broadcast(
        &mut self,
        town: u16,
        kind: MemeKind,
        outlet: OutletKind,
        edge: u32,
        headline: impl Into<String>,
    ) -> Option<u32> {
        self.broadcast_inner(town, kind, outlet, edge, headline.into(), true, None)
    }

    fn broadcast_inner(
        &mut self,
        town: u16,
        kind: MemeKind,
        outlet: OutletKind,
        edge: u32,
        mut text: String,
        allow_coalesce: bool,
        mutated_from: Option<u32>,
    ) -> Option<u32> {
        while text.len() > 96 {
            text.pop();
        }
        let list = self.by_town.entry(town).or_default();
        if allow_coalesce
            && let Some(existing) = list
                .iter_mut()
                .find(|m| m.kind == kind && m.edge == edge && m.headline == text)
        {
            existing.exposures = existing.exposures.saturating_add(1);
            existing.freshness = 1.0;
            Self::recompute_sentiment(existing);
            let id = existing.id;
            Self::sort_bucket(list);
            return Some(id);
        }
        if list.len() >= MAX_ACTIVE_MEMES {
            Self::sort_bucket(list);
            // Never let a rumor/ad/trend evict a breaking interrupt.
            if !kind.is_interrupt() && list.last().is_some_and(|m| m.kind.is_interrupt()) {
                return None;
            }
            list.pop();
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let entry = ActiveMeme {
            id,
            town,
            kind,
            outlet,
            edge,
            freshness: 1.0,
            exposures: 1,
            fatigue: 0.0,
            backlash: 0.0,
            sentiment: if kind.is_interrupt() { 0.85 } else { 0.75 },
            contradiction: 0.0,
            headline: text,
            mutated_from: mutated_from.filter(|&p| p != id),
        };
        list.push(entry);
        Self::sort_bucket(list);
        Some(id)
    }

    /// Repeats an existing broadcast (drives fatigue flip at high exposure).
    pub fn repeat_broadcast(&mut self, meme_id: u32, times: u32) -> bool {
        if times == 0 {
            return false;
        }
        for list in self.by_town.values_mut() {
            if let Some(m) = list.iter_mut().find(|m| m.id == meme_id) {
                m.exposures = m.exposures.saturating_add(times);
                m.freshness = 1.0;
                Self::recompute_sentiment(m);
                Self::sort_bucket(list);
                return true;
            }
        }
        false
    }

    /// Injects empirical contradiction (rejects non-finite values without wiping state).
    pub fn apply_reality_check(&mut self, meme_id: u32, contradiction: f32) -> bool {
        if !contradiction.is_finite() {
            return false;
        }
        for list in self.by_town.values_mut() {
            if let Some(m) = list.iter_mut().find(|m| m.id == meme_id) {
                m.contradiction = contradiction.clamp(0.0, 1.0);
                Self::recompute_sentiment(m);
                return true;
            }
        }
        false
    }

    /// Mutates a viral meme into a fresh descendant quote/slang card (never self-cycles).
    pub fn mutate(&mut self, parent_id: u32, new_headline: impl Into<String>) -> Option<u32> {
        let mut found = None;
        for list in self.by_town.values() {
            if let Some(p) = list.iter().find(|m| m.id == parent_id) {
                found = Some((p.town, p.kind, p.outlet, p.edge, p.headline.clone()));
                break;
            }
        }
        let (town, kind, outlet, edge, parent_text) = found?;
        let mut text = new_headline.into();
        while text.len() > 96 {
            text.pop();
        }
        if text == parent_text {
            return None;
        }
        self.broadcast_inner(town, kind, outlet, edge, text, false, Some(parent_id))
    }

    /// Decays freshness each simulated hour and prunes expired memes.
    /// Non-interrupt rumors decay slightly faster than urgent civic alerts.
    pub fn decay_hour(&mut self) {
        for list in self.by_town.values_mut() {
            for m in list.iter_mut() {
                let rate = if m.kind.is_interrupt() { 0.04 } else { 0.06 };
                m.freshness = (m.freshness - rate).max(0.0);
            }
            list.retain(|m| m.freshness > 0.01);
        }
        self.by_town.retain(|_, v| !v.is_empty());
    }

    /// Evaluates one resident's reaction deterministically without mutating any person state.
    #[must_use]
    pub fn react(&self, traits: PersonaTraits, meme_id: u32) -> Option<MemeReaction> {
        let m = self
            .by_town
            .get(&traits.town)?
            .iter()
            .find(|m| m.id == meme_id)?;
        let skep = f32::from(traits.skepticism) / 255.0;
        let soc = f32::from(traits.social) / 255.0;
        let stat = f32::from(traits.status) / 255.0;
        let imp = f32::from(traits.impulsive) / 255.0;
        let pull = match m.kind {
            MemeKind::News | MemeKind::TrafficAlert | MemeKind::SupplyAlert => 0.70 + 0.30 * imp,
            MemeKind::ProductAd => (0.50 * stat + 0.40 * imp - 0.85 * skep).max(0.0),
            MemeKind::Rumor => (0.55 * soc + 0.30 * imp - 0.70 * skep).max(0.0),
            MemeKind::Cultural => (0.60 * soc + 0.30 * stat - 0.55 * skep).max(0.0),
        };
        // Negative sentiment (cringe/backlash/fatigue) repels even susceptible residents.
        let effective = if m.sentiment < 0.0 {
            m.sentiment * (0.45 + 0.55 * (soc * 0.5 + stat * 0.5 + skep * 0.5).min(1.0))
        } else {
            m.sentiment * pull
        };
        let affinity = effective.clamp(-1.0, 1.0);
        Some(MemeReaction {
            meme_id,
            affinity,
            adopted: affinity >= 0.28,
            flipped_negative: affinity <= -0.25,
        })
    }

    /// Writes up to `max_cards` prioritized phone-feed cards for `town` (urgent first).
    pub fn fill_phone_feed(&self, town: u16, max_cards: usize, out: &mut Vec<PhoneFeedCard>) {
        out.clear();
        for m in self.active_in(town).iter().take(max_cards) {
            out.push(PhoneFeedCard {
                meme_id: m.id,
                kind: m.kind,
                outlet: m.outlet,
                urgent: m.kind.is_interrupt(),
                sentiment: m.sentiment,
                headline: m.headline.clone(),
            });
        }
    }

    fn recompute_sentiment(m: &mut ActiveMeme) {
        let exp = m.exposures as f32;
        let base = if m.kind.is_interrupt() { 0.85 } else { 0.75 };
        m.fatigue = match m.kind {
            MemeKind::ProductAd => ((exp - 3.0).max(0.0) * 0.14).min(1.0),
            MemeKind::Cultural | MemeKind::Rumor => ((exp - 5.0).max(0.0) * 0.10).min(1.0),
            MemeKind::News | MemeKind::TrafficAlert | MemeKind::SupplyAlert => {
                ((exp - 10.0).max(0.0) * 0.03).min(0.45)
            }
        };
        m.backlash = (m.contradiction * 1.15).min(1.15);
        m.sentiment = (base - m.fatigue - m.backlash).clamp(-1.0, 1.0);
    }

    fn sort_bucket(list: &mut [ActiveMeme]) {
        list.sort_by(|a, b| {
            b.kind
                .is_interrupt()
                .cmp(&a.kind.is_interrupt())
                .then_with(|| b.freshness.total_cmp(&a.freshness))
                .then_with(|| b.id.cmp(&a.id))
        });
    }
}
