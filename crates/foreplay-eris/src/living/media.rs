//! Mainstream media, paid commercials, Eristagram feed, memes, and backlash.
//!
//! [`MediaWorld`] lives alongside [`World`] with zero changes to [`World`] or
//! `pack`: town radio/TV/Eristagram outlets earn exact integer cents from paid
//! ads, auto-ingest real [`World`] chronicle events into a diegetic phone feed,
//! track sparse per-citizen meme impressions (`<= 24 B` payload per engaged
//! citizen), model values/social-proof/need susceptibility, ad fatigue (8+
//! exposures flips negative), youth cringe decay, comedic quote mutation, and
//! reality-check scandal backlash that flips place demand pull negative.
//!
//! Zero GPU, zero LLM, zero `unsafe`, zero new dependencies.

use crate::living::circles::Values;
use crate::living::land::PlaceId;
use crate::living::life::{DAY, Id, STRANGER};
use crate::living::rng::Rng;
use crate::living::story::{Event, EventId, What, dollars};
use crate::living::voice::{
    ClaimSource, MemeId, OutletId, Register, SpeakLine, SpeechAct, VoiceId,
};
use crate::living::world::{Purse, World};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Hard cap on simultaneously active memes per town.
pub const MAX_ACTIVE_MEMES: usize = 32;

/// Maximum remembered meme impressions stored per engaged citizen.
pub const MAX_PERSON_MEMES: usize = 3;

/// Maximum retained Eristagram posts per town.
pub const MAX_FEED_POSTS_PER_TOWN: usize = 48;

/// Exposure count at which ad fatigue snaps negative.
pub const AD_FATIGUE_EXPOSURES: u8 = 8;

/// Reality quality threshold below which hype triggers a backlash scandal.
pub const SCANDAL_THRESHOLD: f32 = -0.25;

/// Broadcast or social-feed outlet category.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OutletKind {
    Radio,
    Tv,
    Eristagram,
}

/// A town radio station, local TV channel, or Eristagram social feed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Outlet {
    pub id: OutletId,
    pub name: String,
    pub kind: OutletKind,
    pub town: u16,
    pub owner: Option<Id>,
    pub till: i64,
    pub bias: Values,
    pub ad_price: i64,
    pub reach: f32,
}

/// Kind of cultural unit circulating through media and word-of-mouth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemeKind {
    Quote,
    News,
    Ad,
    Trend,
    Style,
    Place,
    Rumor,
}

/// Active meme, commercial, news bulletin, style trend, or backlash rumor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Meme {
    pub id: MemeId,
    pub kind: MemeKind,
    pub outlet: Option<OutletId>,
    pub poster: Option<Id>,
    pub about_event: Option<EventId>,
    pub about_place: Option<PlaceId>,
    pub line: String,
    pub bias: Values,
    pub valence: f32,
    pub reach: f32,
    pub freshness: f32,
    pub peak_cool: f32,
    pub age_bucket: f32,
    pub paid_by: Option<Id>,
    pub exposures: u32,
    pub shares: u32,
    pub mocks: u32,
    pub mutated_from: Option<MemeId>,
    pub exposed_scandal: bool,
}

/// A diegetic Eristagram phone-feed post backed by real world activity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedPost {
    pub id: u32,
    pub town: u16,
    pub meme_id: MemeId,
    pub author: Option<Id>,
    pub about_event: Option<EventId>,
    pub about_place: Option<PlaceId>,
    pub caption: String,
    pub day: u32,
    pub likes: u32,
    pub shares: u32,
    pub mock_comments: u32,
}

/// Compact 8-byte record of one citizen's reaction to one meme.
///
/// `meme == MemeId(0)` denotes an empty slot (live meme IDs start at `1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(C)]
pub struct MemeImpression {
    pub meme: MemeId,
    /// Signed sentiment from `-127` (hates / mocks) to `+127` (adopted / obsessed).
    pub impression: i8,
    /// Exposure count (saturates at 255).
    pub heard: u8,
    /// Snapshot age bracket (`0`: 18-29, `1`: 30-44, `2`: 45-59, `3`: 60+).
    pub age_group: u8,
}

const _: () = assert!(core::mem::size_of::<MemeImpression>() <= 8);

/// Sparse per-citizen media memory (`3 * 8 = 24 B` exact payload).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersonMediaState {
    pub entries: [MemeImpression; MAX_PERSON_MEMES],
}

const _: () = assert!(core::mem::size_of::<PersonMediaState>() <= 24);

impl PersonMediaState {
    /// Iterate over populated impressions.
    pub fn iter(&self) -> impl Iterator<Item = &MemeImpression> {
        self.entries.iter().filter(|e| e.meme.0 != 0)
    }

    /// Look up one meme impression by id.
    pub fn get(&self, meme: MemeId) -> Option<&MemeImpression> {
        if meme.0 == 0 {
            return None;
        }
        self.entries.iter().find(|e| e.meme == meme)
    }

    /// Mutable lookup for one meme impression by id.
    pub fn get_mut(&mut self, meme: MemeId) -> Option<&mut MemeImpression> {
        if meme.0 == 0 {
            return None;
        }
        self.entries.iter_mut().find(|e| e.meme == meme)
    }

    /// Insert or update an impression, evicting the weakest slot when full.
    pub fn upsert(&mut self, entry: MemeImpression) {
        if entry.meme.0 == 0 {
            return;
        }
        if let Some(slot) = self.entries.iter_mut().find(|e| e.meme == entry.meme) {
            *slot = entry;
            return;
        }
        if let Some(empty) = self.entries.iter_mut().find(|e| e.meme.0 == 0) {
            *empty = entry;
            return;
        }
        let victim = (0..MAX_PERSON_MEMES)
            .min_by_key(|&i| {
                let e = self.entries[i];
                (e.impression.unsigned_abs(), e.heard)
            })
            .unwrap_or(0);
        self.entries[victim] = entry;
    }

    /// Remove any entry matching `meme`.
    pub fn remove(&mut self, meme: MemeId) {
        for slot in &mut self.entries {
            if slot.meme == meme {
                *slot = MemeImpression::default();
            }
        }
    }

    /// True when no slots are populated.
    pub fn is_empty(&self) -> bool {
        self.entries.iter().all(|e| e.meme.0 == 0)
    }
}

/// Immediate outcome of exposing one citizen to a meme or commercial.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExposureOutcome {
    Adopted,
    Shared,
    Ignored,
    Mocked,
    Fatigued,
    Rejected,
}

/// Sidecar media simulation holding outlets, active memes, Eristagram feed, and
/// sparse per-citizen meme impressions.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MediaWorld {
    pub outlets: Vec<Outlet>,
    pub active_memes: Vec<Meme>,
    pub feed: Vec<FeedPost>,
    pub people: BTreeMap<Id, PersonMediaState>,
    pub day: u32,
    meme_town: BTreeMap<MemeId, u16>,
    next_meme_id: u32,
    next_post_id: u32,
    last_ingested_event: EventId,
    last_style_trend_day: Option<u32>,
    seed: u64,
}

/// Discretize chronological age into 4 bracket indices (`0`..=`3`).
#[inline]
pub fn age_group_of(age: u32) -> u8 {
    match age {
        0..=29 => 0,
        30..=44 => 1,
        45..=59 => 2,
        _ => 3,
    }
}

/// Map chronological age onto a normalized `0.0..=1.0` age bucket.
#[inline]
pub fn age_bucket_of(age: u32) -> f32 {
    match age_group_of(age) {
        0 => 0.20,
        1 => 0.45,
        2 => 0.72,
        _ => 0.95,
    }
}

impl MediaWorld {
    /// Construct an empty media container seeded for deterministic variation.
    pub fn new(seed: u64) -> Self {
        Self {
            outlets: Vec::new(),
            active_memes: Vec::new(),
            feed: Vec::new(),
            people: BTreeMap::new(),
            day: 0,
            meme_town: BTreeMap::new(),
            next_meme_id: 1,
            next_post_id: 1,
            last_ingested_event: 1,
            last_style_trend_day: None,
            seed,
        }
    }

    /// Construct a media container pre-seeded with default outlets for every town.
    pub fn for_world(world: &World, seed: u64) -> Self {
        let mut mw = Self::new(seed);
        for town in 0..world.land.towns.len() as u16 {
            mw.outlets.extend(Self::default_town_outlets(town, seed));
        }
        mw
    }

    /// Default trio of outlets for a town: 1 local Radio, 1 local TV, 1 Eristagram feed.
    pub fn default_town_outlets(town: u16, seed: u64) -> Vec<Outlet> {
        let mut rng = Rng::new(seed ^ u64::from(town).wrapping_mul(0x517C_C1B7_2722_0A95));
        let base = town.saturating_mul(3).saturating_add(1);
        const CALLS: [&str; 6] = ["KSLV", "WBRK", "KTWL", "WCLF", "KMRY", "WLOM"];
        let call = CALLS[(town as usize + rng.below(CALLS.len())) % CALLS.len()];
        let channel = 4 + (town as usize * 3 + rng.below(5)) % 9;
        let lean = |r: &mut Rng, base: [f32; 6]| -> Values {
            Values(base.map(|b| (b + r.range(-0.15, 0.15)).clamp(-1.0, 1.0)))
        };
        let radio_bias = lean(&mut rng, [0.25, 0.10, 0.20, 0.10, 0.30, -0.05]);
        let tv_bias = lean(&mut rng, [0.15, 0.30, 0.35, 0.05, 0.20, -0.10]);
        let gram_bias = lean(&mut rng, [-0.10, 0.25, -0.20, -0.10, -0.05, 0.50]);
        vec![
            Outlet {
                id: OutletId(base),
                name: format!("{call} Local FM"),
                kind: OutletKind::Radio,
                town,
                owner: None,
                till: 0,
                bias: radio_bias,
                ad_price: 2_500,
                reach: 0.45,
            },
            Outlet {
                id: OutletId(base.saturating_add(1)),
                name: format!("Channel {channel} News"),
                kind: OutletKind::Tv,
                town,
                owner: None,
                till: 0,
                bias: tv_bias,
                ad_price: 6_000,
                reach: 0.65,
            },
            Outlet {
                id: OutletId(base.saturating_add(2)),
                name: format!("Eristagram Town {}", town + 1),
                kind: OutletKind::Eristagram,
                town,
                owner: None,
                till: 0,
                bias: gram_bias,
                ad_price: 1_500,
                reach: 0.72,
            },
        ]
    }

    /// Look up an outlet by id.
    pub fn outlet(&self, id: OutletId) -> Option<&Outlet> {
        self.outlets.iter().find(|o| o.id == id)
    }

    /// Look up an active meme by id.
    pub fn meme(&self, id: MemeId) -> Option<&Meme> {
        self.active_memes.iter().find(|m| m.id == id)
    }

    /// Town associated with an active meme, if known.
    pub fn meme_town(&self, id: MemeId) -> Option<u16> {
        self.meme_town.get(&id).copied()
    }

    /// Number of currently active memes assigned to `town`.
    pub fn memes_in_town(&self, town: u16) -> usize {
        self.meme_town.values().filter(|&&t| t == town).count()
    }

    /// Eristagram posts belonging to `town`, oldest first.
    pub fn feed_in_town(&self, town: u16) -> Vec<&FeedPost> {
        self.feed.iter().filter(|p| p.town == town).collect()
    }

    /// Sum of cash currently held in every outlet till (cents).
    pub fn total_tills(&self) -> i64 {
        self.outlets.iter().map(|o| o.till).sum()
    }

    /// Compute signed susceptibility (`-1.0..=1.0`) of `person` to `meme`.
    ///
    /// Combines real `Values` alignment, `ties`/`trust` social proof, internal
    /// vulnerability (`bored`, `lonely`, `strain`, `drunk`), ad fatigue (`>= 8`
    /// exposures flips negative), and youth cringe decay as `meme_avg_age` rises.
    pub fn susceptibility(
        world: &World,
        person: Id,
        meme: &Meme,
        friends_into_it: f32,
        heard_count: u8,
        meme_avg_age: f32,
    ) -> f32 {
        let Some(being) = world.beings.get(person as usize) else {
            return 0.0;
        };
        if !being.alive || !world.is_person(person) {
            return 0.0;
        }
        let p = world.who(person);

        // 1. Values alignment normalized by meme bias mass (handles sparse single-issue biases).
        let bias_mass = meme.bias.0.iter().map(|b| b.abs()).sum::<f32>().max(1.5);
        let dot: f32 = p
            .values
            .0
            .iter()
            .zip(meme.bias.0.iter())
            .map(|(a, b)| a * b)
            .sum::<f32>()
            / bias_mass;
        let value_term = dot.clamp(-1.0, 1.0) * 0.90;

        // 2. Social proof weighted by average tie trust and sociability.
        let avg_trust = if p.ties.is_empty() {
            STRANGER
        } else {
            p.ties.iter().map(|t| t.trust).sum::<f32>() / p.ties.len() as f32
        };
        let social_proof =
            friends_into_it.clamp(0.0, 1.0) * (0.28 + 0.42 * avg_trust + 0.20 * p.nature.social);

        // 3. Need / distraction vulnerability.
        let ad_mult = if meme.kind == MemeKind::Ad { 1.15 } else { 0.9 };
        let need_open = (0.24 * p.bored
            + 0.16 * p.lonely
            + 0.12 * p.strain.0
            + 0.18 * p.drunk.clamp(0.0, 1.0))
            * ad_mult;

        // 4. Valence & freshness (outrage rumors still travel; slick hype can't beat core opposition).
        let is_backlash_rumor = meme.kind == MemeKind::Rumor
            && meme.mutated_from.is_some()
            && meme.valence < -0.2;
        let valence_term = if meme.exposed_scandal {
            meme.valence.min(-0.4) * 1.15
        } else if is_backlash_rumor {
            meme.valence.abs() * 0.28
        } else {
            meme.valence * 0.18
        };
        let freshness_term = meme.freshness.clamp(0.0, 1.0) * 0.12;

        let mut base = value_term + social_proof + need_open + valence_term + freshness_term;

        // 5. Cringe decay: younger crowds abandon memes dominated by older cohorts.
        if meme.kind != MemeKind::News && meme_avg_age.is_finite() {
            let p_age = age_bucket_of(p.age);
            let age_gap = (meme_avg_age - p_age).max(0.0);
            if age_gap > 0.18 {
                let sensitivity = if p.age < 32 { 1.65 } else { 0.70 };
                base -= age_gap * sensitivity;
            }
            if p.age < 32 && meme_avg_age > 0.55 {
                base -= 0.28 * meme.peak_cool.clamp(0.25, 1.0);
            }
        }

        // 6. Ad fatigue: 3..=7 wears thin; 8+ flips decisively negative.
        if heard_count >= AD_FATIGUE_EXPOSURES {
            let over = (heard_count - (AD_FATIGUE_EXPOSURES - 1)) as f32;
            if meme.kind == MemeKind::Ad {
                base = base * 0.22 - (0.62 + 0.14 * over);
            } else {
                base = base * 0.40 - (0.36 + 0.08 * over);
            }
        } else if heard_count >= 3 {
            let wear = (heard_count - 2) as f32;
            let rate = if meme.kind == MemeKind::Ad { 0.075 } else { 0.035 };
            base -= wear * rate;
        }

        base.clamp(-1.0, 1.0)
    }

    /// Pay for a commercial in exact integer cents, moving funds directly from
    /// `buyer_purse` into `outlet.till` with zero money created or destroyed.
    ///
    /// Returns `Err` and moves `$0` if `buyer_purse` lacks sufficient funds.
    #[allow(clippy::too_many_arguments)]
    pub fn buy_ad(
        &mut self,
        world: &mut World,
        buyer_purse: Purse,
        outlet_id: OutletId,
        line: String,
        place: Option<PlaceId>,
        bias: Values,
        cost: i64,
    ) -> Result<MemeId, &'static str> {
        if cost <= 0 {
            return Err("ad cost must be positive");
        }
        if line.trim().is_empty() {
            return Err("empty ad copy");
        }
        let Some(outlet_idx) = self.outlets.iter().position(|o| o.id == outlet_id) else {
            return Err("unknown outlet");
        };
        let (town, outlet_reach, outlet_ad_price, outlet_kind) = {
            let o = &self.outlets[outlet_idx];
            (o.town, o.reach, o.ad_price, o.kind)
        };
        if self.outlets[outlet_idx].till.checked_add(cost).is_none() {
            return Err("outlet till overflow");
        }

        // Exact integer cent debit directly into outlet till (no double-counting in world.outside).
        Self::debit_exact(world, buyer_purse, cost)?;
        self.outlets[outlet_idx].till += cost;

        let paid_by = match buyer_purse {
            Purse::Person(id) => Some(id),
            Purse::Firm(idx) => world.firms.get(idx as usize).and_then(|f| f.boss),
            Purse::Town(_) | Purse::Outside => None,
        };
        let spend_scale = (cost as f32 / outlet_ad_price.max(1) as f32).clamp(0.4, 1.5);
        let meme_id = self.alloc_meme_id();
        let meme = Meme {
            id: meme_id,
            kind: MemeKind::Ad,
            outlet: Some(outlet_id),
            poster: paid_by,
            about_event: None,
            about_place: place,
            line: line.clone(),
            bias,
            valence: 0.65,
            reach: (outlet_reach * spend_scale).clamp(0.1, 1.0),
            freshness: 1.0,
            peak_cool: 0.55,
            age_bucket: if outlet_kind == OutletKind::Eristagram {
                0.28
            } else {
                0.48
            },
            paid_by,
            exposures: 0,
            shares: 0,
            mocks: 0,
            mutated_from: None,
            exposed_scandal: false,
        };
        self.insert_meme(town, meme, None);

        if outlet_kind == OutletKind::Eristagram {
            self.push_feed_post(FeedPost {
                id: 0,
                town,
                meme_id,
                author: paid_by,
                about_event: None,
                about_place: place,
                caption: format!("SPONSORED: {line}"),
                day: self.day,
                likes: 0,
                shares: 0,
                mock_comments: 0,
            });
        }
        Ok(meme_id)
    }

    /// Expose one citizen to an active meme and update sparse impressions & metrics.
    pub fn expose_person(
        &mut self,
        world: &World,
        person: Id,
        meme_id: MemeId,
        friends_into_it: f32,
        seed: u64,
    ) -> ExposureOutcome {
        let Some(being) = world.beings.get(person as usize) else {
            return ExposureOutcome::Ignored;
        };
        if !being.alive || !world.is_person(person) {
            return ExposureOutcome::Ignored;
        }
        let Some(meme_idx) = self.active_memes.iter().position(|m| m.id == meme_id) else {
            return ExposureOutcome::Ignored;
        };

        let p = world.who(person);
        let p_age_group = age_group_of(p.age);
        let p_age_bucket = age_bucket_of(p.age);
        let prev = self
            .people
            .get(&person)
            .and_then(|s| s.get(meme_id))
            .copied()
            .unwrap_or(MemeImpression {
                meme: meme_id,
                impression: 0,
                heard: 0,
                age_group: p_age_group,
            });
        let heard_after = prev.heard.saturating_add(1);

        let (score, is_ad, is_scandal, avg_age) = {
            let m = &self.active_memes[meme_idx];
            (
                Self::susceptibility(world, person, m, friends_into_it, heard_after, m.age_bucket),
                m.kind == MemeKind::Ad,
                m.exposed_scandal,
                m.age_bucket,
            )
        };
        let mut rng = Rng::new(
            seed ^ u64::from(person).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ u64::from(meme_id.0).wrapping_mul(0xBF58_476D_1CE4_E5B9),
        );
        let noisy = (score + rng.range(-0.07, 0.07)).clamp(-1.0, 1.0);

        let outcome = if is_scandal && score < 0.0 {
            ExposureOutcome::Mocked
        } else if heard_after >= AD_FATIGUE_EXPOSURES && is_ad && score < 0.0 {
            ExposureOutcome::Fatigued
        } else if heard_after >= AD_FATIGUE_EXPOSURES && score < -0.15 {
            ExposureOutcome::Fatigued
        } else if noisy >= 0.56 {
            ExposureOutcome::Shared
        } else if noisy >= 0.14 {
            ExposureOutcome::Adopted
        } else if noisy <= -0.34 {
            ExposureOutcome::Mocked
        } else if noisy <= -0.10 {
            ExposureOutcome::Rejected
        } else {
            ExposureOutcome::Ignored
        };

        // Compute new quantized impression in [-127, 127].
        let old = i16::from(prev.impression);
        let next_imp: i8 = match outcome {
            ExposureOutcome::Shared => {
                let boost = (score.max(0.45) * 95.0).round() as i16;
                old.max(0).saturating_add(boost).clamp(48, 127) as i8
            }
            ExposureOutcome::Adopted => {
                let boost = (score.max(0.25) * 72.0).round() as i16;
                old.max(0).saturating_add(boost).clamp(24, 127) as i8
            }
            ExposureOutcome::Fatigued => {
                let drop = 34 + i16::from(heard_after.saturating_sub(AD_FATIGUE_EXPOSURES)) * 12;
                old.min(0).saturating_sub(drop).clamp(-127, -24) as i8
            }
            ExposureOutcome::Mocked => {
                let drop = (score.abs().max(0.35) * 85.0).round() as i16;
                old.min(0).saturating_sub(drop).clamp(-127, -32) as i8
            }
            ExposureOutcome::Rejected => {
                let drop = (score.abs().max(0.18) * 52.0).round() as i16;
                old.saturating_sub(drop).clamp(-127, -10) as i8
            }
            ExposureOutcome::Ignored => {
                let damped = (old * 3) / 4;
                damped.clamp(-127, 127) as i8
            }
        };

        self.people
            .entry(person)
            .or_default()
            .upsert(MemeImpression {
                meme: meme_id,
                impression: next_imp,
                heard: heard_after,
                age_group: p_age_group,
            });

        // Update meme circulation stats & demographic drift.
        let m = &mut self.active_memes[meme_idx];
        m.exposures = m.exposures.saturating_add(1);
        match outcome {
            ExposureOutcome::Shared => {
                m.shares = m.shares.saturating_add(1);
                m.reach = (m.reach + 0.035).min(1.0);
                m.age_bucket = (avg_age * 0.72 + p_age_bucket * 0.28).clamp(0.0, 1.0);
                if p.age < 32 {
                    m.peak_cool = m.peak_cool.max((m.reach * 0.6 + m.freshness * 0.4).min(1.0));
                }
            }
            ExposureOutcome::Adopted => {
                m.reach = (m.reach + 0.015).min(1.0);
                m.age_bucket = (avg_age * 0.85 + p_age_bucket * 0.15).clamp(0.0, 1.0);
                if p.age < 32 {
                    m.peak_cool = m.peak_cool.max((m.reach * 0.45 + m.freshness * 0.35).min(1.0));
                }
            }
            ExposureOutcome::Mocked => {
                m.mocks = m.mocks.saturating_add(1);
                if !m.exposed_scandal && !(m.kind == MemeKind::Rumor && m.mutated_from.is_some()) {
                    m.valence = (m.valence - 0.02).max(-1.0);
                }
            }
            ExposureOutcome::Fatigued | ExposureOutcome::Rejected | ExposureOutcome::Ignored => {}
        }

        // Mirror engagement onto any linked Eristagram feed post.
        for post in self.feed.iter_mut().filter(|p| p.meme_id == meme_id) {
            match outcome {
                ExposureOutcome::Shared => {
                    post.likes = post.likes.saturating_add(1);
                    post.shares = post.shares.saturating_add(1);
                }
                ExposureOutcome::Adopted => {
                    post.likes = post.likes.saturating_add(1);
                }
                ExposureOutcome::Mocked => {
                    post.mock_comments = post.mock_comments.saturating_add(1);
                }
                ExposureOutcome::Fatigued | ExposureOutcome::Rejected | ExposureOutcome::Ignored => {}
            }
        }
        outcome
    }

    /// Deterministically twist a spoken quote or headline into a comedic rumor variant.
    pub fn mutate_quote(line: &str, seed: u64) -> String {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return String::new();
        }
        let mut rng = Rng::new(seed ^ 0xD1B5_4A32_D192_ED03);
        const SWAPS: [(&str, &str); 14] = [
            ("good", "haunted"),
            ("cheap", "basically free"),
            ("dear", "highway robbery"),
            ("late", "three days late"),
            ("diner", "mystery shack"),
            ("deer", "six-foot elk"),
            ("bear", "giant angry bear"),
            ("said", "swore up and down"),
            ("walked", "bolted"),
            ("tiny", "massive"),
            ("friend", "secret rival"),
            ("bought", "quietly cornered"),
            ("dropped", "hurled"),
            ("fine", "totally doomed"),
        ];
        let mut changed = false;
        let mut words: Vec<String> = trimmed
            .split_whitespace()
            .map(|tok| {
                let core = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '$');
                let lower = core.to_ascii_lowercase();
                if let Some(&(_, rep)) = SWAPS.iter().find(|(k, _)| *k == lower)
                    && rng.chance(0.85)
                {
                    changed = true;
                    return tok.replace(core, rep);
                }
                if let Ok(num) = core.parse::<i64>()
                    && num > 0
                    && num < 10_000
                    && rng.chance(0.8)
                {
                    changed = true;
                    let inflated = num.saturating_mul(2 + rng.below(3) as i64);
                    return tok.replace(core, &inflated.to_string());
                }
                tok.to_string()
            })
            .collect();

        if words.len() > 9 && rng.chance(0.45) {
            words.truncate(rng.range(6.0, 9.0) as usize);
            changed = true;
        }
        let body = words.join(" ");
        const PREFIXES: [&str; 4] = [
            "Heard it twice: ",
            "People swear ",
            "Word on Elm Street is ",
            "Allegedly, ",
        ];
        const SUFFIXES: [&str; 4] = [
            " — or twice that, depending who you ask.",
            " (allegedly).",
            " right before the lights went out.",
            " and honestly nobody blinked.",
        ];
        if !changed || rng.chance(0.55) {
            let p = PREFIXES[rng.below(PREFIXES.len())];
            let s = SUFFIXES[rng.below(SUFFIXES.len())];
            if rng.chance(0.5) {
                format!("{p}{body}")
            } else {
                format!("{body}{s}")
            }
        } else {
            body
        }
    }

    /// Check hyped claims against reality. When `reality_quality < -0.25`, marks
    /// the original meme as an exposed scandal, flips its valence and existing
    /// impressions negative, and spawns a backlash anti-meme.
    pub fn reality_check(
        &mut self,
        meme_id: MemeId,
        reality_quality: f32,
        critic: Option<Id>,
        day: u32,
    ) -> Option<MemeId> {
        if !reality_quality.is_finite() || reality_quality >= SCANDAL_THRESHOLD {
            return None;
        }
        let orig_idx = self.active_memes.iter().position(|m| m.id == meme_id)?;
        if self.active_memes[orig_idx].exposed_scandal {
            return None;
        }
        let town = self.meme_town.get(&meme_id).copied().unwrap_or(0);
        let neg_valence = reality_quality.clamp(-1.0, -0.35);

        let (about_event, about_place, outlet, orig_bias, orig_line, orig_reach) = {
            let orig = &mut self.active_memes[orig_idx];
            orig.exposed_scandal = true;
            orig.valence = neg_valence;
            orig.freshness = orig.freshness.min(0.45);
            (
                orig.about_event,
                orig.about_place,
                orig.outlet,
                orig.bias,
                orig.line.clone(),
                orig.reach,
            )
        };

        // Betrayed hype flips prior positive impressions of the original meme negative.
        let betrayal = (neg_valence * 90.0).round().clamp(-127.0, -35.0) as i8;
        for state in self.people.values_mut() {
            if let Some(entry) = state.get_mut(meme_id)
                && entry.impression > 0
            {
                entry.impression = betrayal;
            }
        }

        let anti_id = self.alloc_meme_id();
        let snippet: String = orig_line.chars().take(48).collect();
        let anti_line = format!("EXPOSED: \"{snippet}\" did not live up to the hype (day {day})");
        let anti_meme = Meme {
            id: anti_id,
            kind: MemeKind::Rumor,
            outlet,
            poster: critic,
            about_event,
            about_place,
            line: anti_line.clone(),
            bias: Values(orig_bias.0.map(|v| -v)),
            valence: neg_valence.clamp(-1.0, -0.45),
            reach: (orig_reach + 0.20).clamp(0.45, 1.0),
            freshness: 1.0,
            peak_cool: 0.70,
            age_bucket: 0.30,
            paid_by: None,
            exposures: 0,
            shares: 0,
            mocks: 0,
            mutated_from: Some(meme_id),
            exposed_scandal: false,
        };
        self.insert_meme(town, anti_meme, Some(meme_id));

        self.push_feed_post(FeedPost {
            id: 0,
            town,
            meme_id: anti_id,
            author: critic,
            about_event,
            about_place,
            caption: anti_line,
            day,
            likes: 0,
            shares: 0,
            mock_comments: 0,
        });
        Some(anti_id)
    }

    /// Signed pull (`-1.0..=1.0`) a citizen currently feels toward `place` from
    /// ads, memes, fatigue, or backlash scandals.
    pub fn demand_pull(&self, person: Id, place: PlaceId) -> f32 {
        let Some(state) = self.people.get(&person) else {
            return 0.0;
        };
        let mut pull = 0.0f32;
        for entry in state.iter() {
            let Some(m) = self.meme(entry.meme) else {
                continue;
            };
            if m.about_place != Some(place) {
                continue;
            }
            let strength = f32::from(entry.impression) / 127.0;
            let weight = (0.45 + 0.55 * m.freshness).clamp(0.15, 1.0);
            let is_backlash = (m.kind == MemeKind::Rumor && m.valence < -0.2)
                || m.mutated_from
                    .is_some_and(|src| self.meme(src).is_some_and(|s| s.exposed_scandal));
            if m.exposed_scandal {
                let shock = strength.abs().max(0.45) * m.valence.abs().max(0.5);
                pull -= shock * weight;
            } else if is_backlash {
                if strength >= 0.0 {
                    pull -= strength * weight * 0.95;
                } else {
                    pull -= strength * weight * 0.25;
                }
            } else {
                pull += strength * weight;
            }
        }
        pull.clamp(-1.0, 1.0)
    }

    /// Ingest recent real [`World`] chronicle events (plus occasional makeup
    /// trends) into Eristagram [`FeedPost`]s and corresponding active memes.
    pub fn ingest_world_events(&mut self, world: &World, max_new: usize) -> Vec<MemeId> {
        self.day = world.now / DAY;
        if max_new == 0 {
            return Vec::new();
        }
        let mut candidates: Vec<(EventId, Event, f32)> = world
            .book
            .events
            .numbered()
            .filter(|(id, e)| *id >= self.last_ingested_event && Self::is_feedworthy(e.what))
            .map(|(id, e)| (id, *e, e.what.weight()))
            .collect();
        self.last_ingested_event = world.book.events.len() as EventId;
        candidates.sort_by(|a, b| b.2.total_cmp(&a.2).then(b.0.cmp(&a.0)));
        candidates.truncate(max_new);

        let mut created = Vec::new();
        for (event_id, ev, _) in candidates {
            let town = ev
                .place
                .and_then(|p| world.land.places.get(p as usize))
                .map(|pl| pl.town)
                .or_else(|| world.beings.get(ev.who as usize).map(|b| b.town))
                .unwrap_or(0);
            let author = Some(ev.who)
                .filter(|&id| id as usize <= world.beings.len().saturating_sub(1) && world.is_person(id))
                .or_else(|| {
                    ev.other.filter(|&id| {
                        id as usize <= world.beings.len().saturating_sub(1) && world.is_person(id)
                    })
                });
            let (kind, valence, bias, tag) = Self::event_framing(ev.what);
            let line = world.say(event_id);
            let caption = format!("{line} {tag}");
            let outlet = self
                .outlets
                .iter()
                .find(|o| o.town == town && o.kind == OutletKind::Eristagram)
                .map(|o| o.id);
            let meme_id = self.alloc_meme_id();
            let town_slug = world
                .land
                .towns
                .get(town as usize)
                .map_or("town", |t| t.name.as_str());
            let meme = Meme {
                id: meme_id,
                kind,
                outlet,
                poster: author,
                about_event: Some(event_id),
                about_place: ev.place,
                line: line.clone(),
                bias,
                valence,
                reach: (0.28 + 0.08 * ev.what.weight()).clamp(0.25, 0.92),
                freshness: 1.0,
                peak_cool: 0.45,
                age_bucket: 0.34,
                paid_by: None,
                exposures: 0,
                shares: 0,
                mocks: 0,
                mutated_from: None,
                exposed_scandal: false,
            };
            self.insert_meme(town, meme, None);
            self.push_feed_post(FeedPost {
                id: 0,
                town,
                meme_id,
                author,
                about_event: Some(event_id),
                about_place: ev.place,
                caption: format!("{caption} #{town_slug}"),
                day: ev.when / DAY,
                likes: 0,
                shares: 0,
                mock_comments: 0,
            });
            created.push(meme_id);
        }

        // Occasional organic makeup-style trend post when budget remains.
        if created.len() < max_new
            && self
                .last_style_trend_day
                .is_none_or(|last| self.day >= last.saturating_add(7))
            && let Some(meme_id) = self.maybe_ingest_style_trend(world)
        {
            self.last_style_trend_day = Some(self.day);
            created.push(meme_id);
        }
        created
    }

    /// Build a grounded radio/TV/feed news bulletin from recent [`World`] book
    /// events and live grocer pricing, emitting a cacheable [`SpeakLine`].
    pub fn news_bulletin(&mut self, world: &World, outlet_id: OutletId) -> Option<SpeakLine> {
        let outlet = self.outlet(outlet_id)?.clone();
        let best_event = world
            .book
            .events
            .numbered()
            .rev()
            .filter(|(_, e)| e.what != What::Nothing)
            .filter(|(_, e)| {
                let ev_town = e
                    .place
                    .and_then(|p| world.land.places.get(p as usize))
                    .map(|pl| pl.town)
                    .or_else(|| world.beings.get(e.who as usize).map(|b| b.town));
                ev_town == Some(outlet.town)
            })
            .take(120)
            .max_by(|a, b| a.1.what.weight().total_cmp(&b.1.what.weight()).then(a.0.cmp(&b.0)));

        let price_cents = world
            .markets
            .get(outlet.town as usize)
            .map_or(0, |_| world.food_price(outlet.town));
        let price_str = dollars(price_cents);
        let town_name = world
            .land
            .towns
            .get(outlet.town as usize)
            .map_or("town", |t| t.name.as_str());

        let (about_event, about_place, headline) = match best_event {
            Some((ev_id, ev)) => (
                Some(ev_id),
                ev.place,
                format!(
                    "{} reports: {}. Groceries stand at {price_str}.",
                    outlet.name,
                    world.say(ev_id)
                ),
            ),
            None => (
                None,
                None,
                format!(
                    "{} reports a quiet hour in {town_name}. Groceries stand at {price_str}.",
                    outlet.name
                ),
            ),
        };

        let speaker = outlet
            .owner
            .filter(|&id| {
                world
                    .beings
                    .get(id as usize)
                    .is_some_and(|b| b.alive && world.is_person(id))
            })
            .or_else(|| {
                world
                    .people
                    .iter()
                    .copied()
                    .find(|&id| world.beings[id as usize].town == outlet.town)
            })
            .unwrap_or(0);

        let meme_id = self.alloc_meme_id();
        self.insert_meme(
            outlet.town,
            Meme {
                id: meme_id,
                kind: MemeKind::News,
                outlet: Some(outlet.id),
                poster: Some(speaker),
                about_event,
                about_place,
                line: headline.clone(),
                bias: outlet.bias,
                valence: 0.05,
                reach: outlet.reach,
                freshness: 1.0,
                peak_cool: 0.20,
                age_bucket: 0.62,
                paid_by: None,
                exposures: 0,
                shares: 0,
                mocks: 0,
                mutated_from: None,
                exposed_scandal: false,
            },
            None,
        );

        let pace = 1.02;
        let duration_s = SpeakLine::estimate_duration_s(&headline, pace);
        Some(SpeakLine {
            speaker,
            listener: None,
            voice: VoiceId::for_being(world.seed, speaker ^ u32::from(outlet.id.0)),
            text: headline,
            act: SpeechAct::NewsHeadline {
                meme: meme_id,
                outlet: outlet.id,
            },
            register: Register::Authority,
            source: ClaimSource::Meme(meme_id),
            feels: [0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 0.0],
            pace,
            pitch: 0.96,
            slurry: 0.0,
            breath: 0.05,
            volume: 1.05,
            duration_s,
        })
    }

    /// Advance one simulated day: decay freshness, age memes upward, trim stale
    /// posts, and drop vanished memes from sparse citizen state.
    pub fn daily_step(&mut self) {
        self.day = self.day.saturating_add(1);
        let mut dropped = Vec::new();
        for m in &mut self.active_memes {
            let keep = match m.kind {
                MemeKind::Ad => 0.87,
                MemeKind::News => 0.91,
                MemeKind::Rumor if m.mutated_from.is_some() => 0.93,
                _ => 0.90,
            };
            m.freshness *= keep;
            if m.freshness < 0.35 {
                m.peak_cool *= 0.96;
            }
            m.age_bucket = (m.age_bucket + 0.008).min(0.95);
            if m.freshness < 0.02 {
                dropped.push(m.id);
            }
        }
        if !dropped.is_empty() {
            self.active_memes.retain(|m| !dropped.contains(&m.id));
            for id in &dropped {
                self.meme_town.remove(id);
                for state in self.people.values_mut() {
                    state.remove(*id);
                }
            }
            self.people.retain(|_, s| !s.is_empty());
        }

        // Trim oldest feed posts per town beyond cap.
        let mut town_counts: BTreeMap<u16, usize> = BTreeMap::new();
        for p in &self.feed {
            *town_counts.entry(p.town).or_default() += 1;
        }
        if town_counts.values().any(|&c| c > MAX_FEED_POSTS_PER_TOWN) {
            let mut keep_rev = Vec::with_capacity(self.feed.len());
            let mut seen: BTreeMap<u16, usize> = BTreeMap::new();
            for post in self.feed.drain(..).rev() {
                let c = seen.entry(post.town).or_default();
                if *c < MAX_FEED_POSTS_PER_TOWN {
                    *c += 1;
                    keep_rev.push(post);
                }
            }
            keep_rev.reverse();
            self.feed = keep_rev;
        }
    }

    // ---- internals ----

    fn alloc_meme_id(&mut self) -> MemeId {
        let id = MemeId(self.next_meme_id.max(1));
        self.next_meme_id = id.0.saturating_add(1).max(1);
        id
    }

    fn insert_meme(&mut self, town: u16, meme: Meme, protect: Option<MemeId>) {
        while self.memes_in_town(town) >= MAX_ACTIVE_MEMES {
            let victim = self
                .active_memes
                .iter()
                .enumerate()
                .filter(|(_, m)| self.meme_town.get(&m.id).copied() == Some(town))
                .filter(|(_, m)| Some(m.id) != protect)
                .min_by(|(_, a), (_, b)| {
                    let sa = a.freshness * 0.65
                        + a.reach * 0.35
                        + if a.exposed_scandal { 0.15 } else { 0.0 };
                    let sb = b.freshness * 0.65
                        + b.reach * 0.35
                        + if b.exposed_scandal { 0.15 } else { 0.0 };
                    sa.total_cmp(&sb).then(a.id.cmp(&b.id))
                })
                .map(|(i, _)| i);
            let Some(idx) = victim else {
                break;
            };
            let removed = self.active_memes.remove(idx).id;
            self.meme_town.remove(&removed);
            for state in self.people.values_mut() {
                state.remove(removed);
            }
        }
        self.people.retain(|_, s| !s.is_empty());
        let id = meme.id;
        self.meme_town.insert(id, town);
        self.active_memes.push(meme);
    }

    fn push_feed_post(&mut self, mut post: FeedPost) {
        post.id = self.next_post_id.max(1);
        self.next_post_id = post.id.saturating_add(1).max(1);
        let town = post.town;
        self.feed.push(post);
        let count = self.feed.iter().filter(|p| p.town == town).count();
        if count > MAX_FEED_POSTS_PER_TOWN
            && let Some(idx) = self.feed.iter().position(|p| p.town == town)
        {
            self.feed.remove(idx);
        }
    }

    fn maybe_ingest_style_trend(&mut self, world: &World) -> Option<MemeId> {
        let mut rng = Rng::new(self.seed ^ u64::from(self.day).wrapping_mul(0x94D0_49BB_1331_11EB));
        let mut picked = None;
        let n = world.people.len();
        if n == 0 {
            return None;
        }
        let start = rng.below(n);
        for off in 0..n.min(24) {
            let id = world.people[(start + off) % n];
            if let Some(m) = world.made_up(id, false)
                && matches!(
                    m.style,
                    "Goth"
                        | "Grunge"
                        | "Glitter"
                        | "Disco"
                        | "Pin-up"
                        | "Classic red"
                        | "Soft glam"
                        | "Dewy"
                        | "Sun kissed"
                        | "Smoky"
                )
            {
                picked = Some((id, m.style));
                break;
            }
        }
        let (id, style) = picked?;
        let town = world.beings[id as usize].town;
        let name = world.name(id);
        let line = format!("Everyone is copying {name}'s {style} look this week");
        let meme_id = self.alloc_meme_id();
        let outlet = self
            .outlets
            .iter()
            .find(|o| o.town == town && o.kind == OutletKind::Eristagram)
            .map(|o| o.id);
        self.insert_meme(
            town,
            Meme {
                id: meme_id,
                kind: MemeKind::Style,
                outlet,
                poster: Some(id),
                about_event: None,
                about_place: None,
                line: line.clone(),
                bias: Values([-0.1, 0.2, -0.2, -0.1, 0.0, 0.65]),
                valence: 0.45,
                reach: 0.42,
                freshness: 1.0,
                peak_cool: 0.72,
                age_bucket: age_bucket_of(world.who(id).age),
                paid_by: None,
                exposures: 0,
                shares: 0,
                mocks: 0,
                mutated_from: None,
                exposed_scandal: false,
            },
            None,
        );
        self.push_feed_post(FeedPost {
            id: 0,
            town,
            meme_id,
            author: Some(id),
            about_event: None,
            about_place: None,
            caption: format!("{line} #style"),
            day: self.day,
            likes: 0,
            shares: 0,
            mock_comments: 0,
        });
        Some(meme_id)
    }

    fn debit_exact(world: &mut World, from: Purse, cost: i64) -> Result<(), &'static str> {
        match from {
            Purse::Person(id) => {
                let Some(b) = world.beings.get(id as usize) else {
                    return Err("unknown person");
                };
                if !b.alive || !world.is_person(id) {
                    return Err("invalid person purse");
                }
                let bal = &mut world.who_mut(id).money;
                if *bal < cost {
                    return Err("insufficient funds");
                }
                *bal -= cost;
                Ok(())
            }
            Purse::Firm(idx) => {
                let Some(firm) = world.firms.get(idx as usize) else {
                    return Err("unknown firm");
                };
                if firm.public {
                    let town = world.land.places[firm.place as usize].town;
                    let bal = world
                        .town_cash
                        .get_mut(town as usize)
                        .ok_or("unknown town")?;
                    if *bal < cost {
                        return Err("insufficient funds");
                    }
                    *bal -= cost;
                } else {
                    let bal = &mut world.firms[idx as usize].cash;
                    if *bal < cost {
                        return Err("insufficient funds");
                    }
                    *bal -= cost;
                }
                Ok(())
            }
            Purse::Town(t) => {
                let bal = world.town_cash.get_mut(t as usize).ok_or("unknown town")?;
                if *bal < cost {
                    return Err("insufficient funds");
                }
                *bal -= cost;
                Ok(())
            }
            Purse::Outside => {
                world.outside = world
                    .outside
                    .checked_sub(cost)
                    .ok_or("outside balance overflow")?;
                Ok(())
            }
        }
    }

    fn is_feedworthy(what: What) -> bool {
        use What::*;
        matches!(
            what,
            Crashed
                | CrashedAlone
                | Staged
                | HitAnimal
                | Stole
                | Mugged
                | Burgled
                | CaughtBurglar
                | Arrested
                | Extorted
                | Smashed
                | Bribed
                | Exposed
                | Married
                | Dating
                | FirstKiss
                | BrokeUp
                | StoodUp
                | Flirted
                | Jealous
                | Partied
                | ChildBorn
                | Elected
                | Finished
                | TookStudio
                | WonBig
                | LostBig
                | FoodDear
                | FoodCheap
                | PaysMore
                | WentUnder
                | Foreclosed
                | Strike
                | RaiseWon
                | Scared
                | Mauled
                | TookHen
                | DiedOut
                | CameBack
                | FishedOut
                | Restocked
                | Fought
                | Snapped
                | FellOut
                | Betrayed
                | ToldWrong
        )
    }

    fn event_framing(what: What) -> (MemeKind, f32, Values, &'static str) {
        use What::*;
        match what {
            Married | Dating | FirstKiss | ChildBorn | Partied => (
                MemeKind::Trend,
                0.55,
                Values([0.65, 0.0, 0.0, 0.15, 0.0, 0.25]),
                "#love",
            ),
            BrokeUp | StoodUp | Flirted | Jealous | Betrayed | FellOut | ToldWrong => (
                MemeKind::Rumor,
                -0.25,
                Values([-0.25, 0.0, -0.25, -0.15, 0.0, 0.45]),
                "#drama",
            ),
            Finished | TookStudio => (
                MemeKind::Quote,
                0.45,
                Values([0.0, 0.20, 0.0, 0.0, 0.65, 0.55]),
                "#studio",
            ),
            FoodDear | FoodCheap | PaysMore | WentUnder | Foreclosed | Strike | RaiseWon => (
                MemeKind::News,
                if matches!(what, FoodCheap | PaysMore | RaiseWon) {
                    0.35
                } else {
                    -0.30
                },
                Values([0.15, 0.70, 0.15, 0.0, 0.40, -0.10]),
                "#prices",
            ),
            Scared | Mauled | TookHen | DiedOut | CameBack | FishedOut | Restocked => (
                MemeKind::Place,
                -0.15,
                Values([0.20, -0.10, 0.10, 0.10, 0.0, 0.35]),
                "#wildlife",
            ),
            Crashed | CrashedAlone | Staged | HitAnimal | Stole | Mugged | Burgled
            | CaughtBurglar | Arrested | Extorted | Smashed | Bribed | Exposed | Fought
            | Snapped => (
                MemeKind::News,
                -0.35,
                Values([0.10, 0.0, 0.75, 0.10, 0.10, -0.20]),
                "#local",
            ),
            WonBig | LostBig | Elected => (
                MemeKind::News,
                0.20,
                Values([0.10, 0.45, 0.35, 0.10, 0.20, 0.10]),
                "#town",
            ),
            _ => (MemeKind::Quote, 0.0, Values::default(), "#feed"),
        }
    }
}

/// Ready-to-render diegetic Eristagram phone card backed by real Eris [`FeedPost`] state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhoneFeedCard {
    pub post_id: u32,
    pub meme_id: MemeId,
    pub author_name: String,
    pub handle: String,
    pub caption: String,
    pub likes: u32,
    pub shares: u32,
    pub mock_comments: u32,
    pub day: u32,
    pub event_cause: Option<EventId>,
    pub exposed_scandal: bool,
}

/// Summary of one daily media economy step (`MediaWorld::step_town_media_economy`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaDayReport {
    pub events_ingested: usize,
    pub ads_bought: usize,
    pub exposures: usize,
    pub shares: usize,
    pub mutations: usize,
    pub money_moved_cents: i64,
}

impl MediaWorld {
    /// Format a [`FeedPost`] into a diegetic Eristagram phone card (`@handle`, caption, stats).
    pub fn format_phone_feed_card(&self, post: &FeedPost, world: &World) -> PhoneFeedCard {
        let author_name = post
            .author
            .filter(|&id| (id as usize) < world.beings.len())
            .map_or_else(|| "Town Desk".to_string(), |id| world.name(id));
        let handle_body: String = author_name
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        let handle = if handle_body.is_empty() {
            "@town_desk".to_string()
        } else {
            format!("@{handle_body}")
        };
        let exposed_scandal = self
            .meme(post.meme_id)
            .is_some_and(|m| m.exposed_scandal);
        PhoneFeedCard {
            post_id: post.id,
            meme_id: post.meme_id,
            author_name,
            handle,
            caption: post.caption.clone(),
            likes: post.likes,
            shares: post.shares,
            mock_comments: post.mock_comments,
            day: post.day,
            event_cause: post.about_event,
            exposed_scandal,
        }
    }

    /// Run one closed daily media-economy tick:
    /// ingest real `World` events → let cash-flush shops buy money-conserving ads →
    /// expose living citizens to active memes/posts → mutate hot shared quotes → decay freshness.
    pub fn step_town_media_economy(
        &mut self,
        world: &mut World,
        max_exposures: usize,
    ) -> MediaDayReport {
        let mut report = MediaDayReport::default();
        report.events_ingested = self.ingest_world_events(world, 6).len();
        self.daily_step();

        // Occasional money-conserving ad buy from the richest firm with comfortable cash headroom.
        if let Some(radio_id) = self
            .outlets
            .iter()
            .find(|o| o.kind == OutletKind::Radio)
            .map(|o| o.id)
        {
            let cost = self
                .outlet(radio_id)
                .map_or(2_500, |o| o.ad_price.max(100));
            if let Some((fi, place, place_name)) = world
                .firms
                .iter()
                .enumerate()
                .filter(|(_, f)| f.cash >= cost * 4)
                .max_by_key(|(_, f)| f.cash)
                .and_then(|(fi, f)| {
                    let p = world.land.places.get(f.place as usize)?;
                    Some((fi, f.place, p.name.clone()))
                })
                && self.day % 7 == 0
                && self
                    .buy_ad(
                        world,
                        Purse::Firm(fi as u32),
                        radio_id,
                        format!("Stop by {place_name} this week!"),
                        Some(place),
                        Values([0.20, 0.55, 0.0, 0.0, 0.30, 0.10]),
                        cost,
                    )
                    .is_ok()
            {
                report.ads_bought += 1;
                report.money_moved_cents += cost;
            }
        }

        // Expose a bounded slice of living citizens to active town memes.
        let meme_ids: Vec<MemeId> = self.active_memes.iter().map(|m| m.id).collect();
        if !meme_ids.is_empty() && max_exposures > 0 {
            let living: Vec<Id> = world
                .people
                .iter()
                .copied()
                .filter(|&id| world.beings.get(id as usize).is_some_and(|b| b.alive))
                .collect();
            if !living.is_empty() {
                for step in 0..max_exposures {
                    let s = self.seed ^ (u64::from(self.day) << 20) ^ (step as u64).wrapping_mul(0x9E37_79B9);
                    let person = living[(s as usize) % living.len()];
                    let mid = meme_ids[((s >> 16) as usize) % meme_ids.len()];
                    let friends_into = if (step % 3) == 0 { 0.4 } else { 0.0 };
                    match self.expose_person(world, person, mid, friends_into, s) {
                        ExposureOutcome::Shared => {
                            report.shares += 1;
                            if (step % 11) == 0
                                && let Some(base) = self.meme(mid).map(|m| m.line.clone())
                            {
                                let _mutated = Self::mutate_quote(&base, s ^ 0xCAFE);
                                report.mutations += 1;
                            }
                        }
                        _ => {}
                    }
                    report.exposures += 1;
                }
            }
        }

        report
    }
}
