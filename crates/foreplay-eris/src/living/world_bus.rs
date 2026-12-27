// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Unified `WorldBus` connecting Eris to Motion, Physiology, Audio, Crumple/Flame,
//! and lockstep Net (`M3`).
//!
//! Zero `unsafe`, zero `unwrap()`, zero new external dependencies, deterministic
//! across clients sharing seed and [`PhysicalIncident`] inputs.

#![forbid(unsafe_code)]

use crate::living::hours::StreetHourBook;
use crate::living::land::PlaceId;
use crate::living::life::{Act, DAY, Id, Mode, Soul, hour};
use crate::living::love::Close;
use crate::living::media::{
    FeedPost, MAX_FEED_POSTS_PER_TOWN, MediaWorld, Meme, MemeKind, OutletKind,
};
use crate::living::story::{EventId, What};
use crate::living::stuff::{Spot, Stuff};
use crate::living::talk::{LineContext, TalkSession, realize_line, register_between};
use crate::living::voice::{
    BadHourMemory, ClaimSource, MemeId, OutletId, Register, SpeakLine, SpeechAct,
};
use crate::living::ways::{Injury, Part};
use crate::living::world::World;
use bevy_math::Vec2;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Hard cap on hero actors receiving full physiology, motion, and audio drives per frame
/// (matches the Fernbank OOM-prevention budget).
pub const HERO_CAP: usize = 64;

/// Maximum injury records retained on one person when ingesting repeated physical incidents.
const MAX_INCIDENT_INJURIES: usize = 4;

/// Window (in game days) used to count recent Eristagram posts in [`WorldBusFrame`].
const RECENT_MEDIA_DAYS: u32 = 3;

/// FNV-1a 64-bit offset basis and prime.
const FNV1A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

/// Physiological target bundle emitted for `foreplay-physiology`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysiologyDrive {
    pub id: Id,
    pub target_hr_bpm: f32,
    pub adrenaline: f32,
    pub breath_rate: f32,
    pub sweat: f32,
    pub fatigue: f32,
    pub pain: f32,
    pub blood_loss_hint: f32,
}

/// Pairwise social-closeness motion intent mirroring [`Close`] verbatim.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DuoIntent {
    HoldHands,
    Dance,
    Kiss,
    Cuddle,
    Asleep,
    Argue,
    Comfort,
}

impl From<Close> for DuoIntent {
    #[inline]
    fn from(value: Close) -> Self {
        match value {
            Close::HoldHands => Self::HoldHands,
            Close::Dance => Self::Dance,
            Close::Kiss => Self::Kiss,
            Close::Cuddle => Self::Cuddle,
            Close::Asleep => Self::Asleep,
            Close::Argue => Self::Argue,
            Close::Comfort => Self::Comfort,
        }
    }
}

/// Locomotion, mood, impairment, gaze, and duo bundle emitted for `foreplay-motion`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionDrive {
    pub id: Id,
    pub at: [f32; 2],
    pub act: Act,
    /// `[happy, sad, angry, afraid, disgusted, surprised, pain]`.
    pub feels: [f32; 7],
    /// `[leg, arm, back, balance]` impairment in `0.0..=1.0`.
    pub impairment: [f32; 4],
    pub duo: Option<(DuoIntent, Id)>,
    pub look_at: Option<Id>,
    pub talks: bool,
}

/// Spatialized speech/broadcast utterance emitted for audio synthesis and lip-sync.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioDrive {
    pub source_id: Id,
    pub at: [f32; 2],
    pub line: SpeakLine,
    pub max_hear_m: f32,
    pub occluded: bool,
    /// `true` when trauma, crime, or a `PhysicalIncident` should barge in (e.g. 10 ms gasp cut).
    pub interrupt: bool,
}

impl AudioDrive {
    /// Deterministic utterance edge ID for start-edge deduplication across frames.
    pub fn utterance_id(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.u32(self.source_id);
        h.u8(u8::from(self.interrupt));
        h.u32(self.line.voice.0);
        for b in self.line.text.as_bytes() {
            h.u8(*b);
        }
        h.finish()
    }
}

/// Whether a chronicle event should trigger an immediate speech interrupt (`barge-in`).
#[inline]
pub fn is_interrupt_event(what: What) -> bool {
    matches!(
        what,
        What::Fought
            | What::Mugged
            | What::Burgled
            | What::Arrested
            | What::Crashed
            | What::CrashedAlone
            | What::Staged
            | What::HitAnimal
            | What::Snapped
            | What::Smashed
            | What::Injured
    )
}

/// One routed audio utterance after 4-tier `AcousticLod`, `SpeechAudioBudget::route_frame`,
/// and `utterance_id` start-edge deduplication.
#[derive(Clone, Debug, PartialEq)]
pub struct RoutedAudio {
    pub utterance_id: u64,
    pub source_id: Id,
    pub lod: crate::living::ursula_wire::AcousticLod,
    pub route: crate::living::ursula_wire::SpeechRoute,
    pub interrupt: bool,
    pub visemes: Vec<crate::living::ursula_wire::VisemeSpan>,
}

/// Route a [`WorldBusFrame`]'s audio through [`SpeechAudioBudget::route_frame`] with
/// `utterance_id` start-edge dedup, 4-tier `AcousticLod`, and timed `0..=14` visemes.
pub fn route_audio_frame(
    frame: &WorldBusFrame,
    budget: &mut crate::living::ursula_wire::SpeechAudioBudget,
    focus_pos: [f32; 2],
    seen_utterances: &mut std::collections::BTreeSet<u64>,
) -> Vec<RoutedAudio> {
    use crate::living::ursula_wire::{
        AcousticLod, SpeechRequest, acoustic_lod_for_distance, to_viseme_spans,
    };

    let mut fresh: Vec<(&AudioDrive, u64, f32, AcousticLod)> = Vec::new();
    for a in &frame.audio {
        let dx = a.at[0] - focus_pos[0];
        let dy = a.at[1] - focus_pos[1];
        let dist_m = (dx * dx + dy * dy).sqrt();
        let lod = acoustic_lod_for_distance(dist_m);
        if lod == AcousticLod::Culled {
            continue;
        }
        let uid = a.utterance_id();
        // Start-edge dedup: only emit synthesis on the first frame an utterance begins
        // (unless it is a fresh emergency interrupt).
        if !a.interrupt && !seen_utterances.insert(uid) {
            continue;
        }
        if a.interrupt {
            seen_utterances.insert(uid);
        }
        fresh.push((a, uid, dist_m, lod));
    }

    if fresh.is_empty() {
        return Vec::new();
    }

    let reqs: Vec<SpeechRequest<'_>> = fresh
        .iter()
        .map(|(a, _, dist_m, _)| SpeechRequest {
            line: &a.line,
            distance_m: *dist_m,
            occlusion_factor: if a.occluded { 0.75 } else { 0.0 },
            direct_occluded: a.occluded,
            is_player_listener: false,
        })
        .collect();
    let routes = budget.route_frame(&reqs);

    fresh
        .into_iter()
        .zip(routes)
        .map(|((a, uid, _, lod), route)| RoutedAudio {
            utterance_id: uid,
            source_id: a.source_id,
            lod,
            route,
            interrupt: a.interrupt,
            visemes: if matches!(lod, AcousticLod::Hero | AcousticLod::Mid) {
                to_viseme_spans(&a.line)
            } else {
                Vec::new()
            },
        })
        .collect()
}

/// Physical world events from `foreplay-crumple`, `foreplay-flame`, `foreplay-hometown`,
/// `foreplay-wetness`, and `stuff.rs` fed back into Eris.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum PhysicalIncident {
    CarCrumple {
        road: u32,
        place: PlaceId,
        driver: Id,
        other: Option<Id>,
        speed_kmh: f32,
        coolant_leaked: bool,
    },
    StructureFire {
        place: PlaceId,
        road: Option<u32>,
        severity: f32,
    },
    CoolantSpill {
        place: PlaceId,
        road: Option<u32>,
        much: f32,
    },
    MedicalEmergency {
        who: Id,
        place: PlaceId,
        severity: f32,
    },
}

/// Receipt proving a [`PhysicalIncident`] updated Chronicle, streets, media, and ground spills.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IncidentReceipt {
    pub event_id: EventId,
    pub road_updated: Option<u32>,
    pub hour_bin: u8,
    pub meme_id: Option<MemeId>,
    pub feed_post_id: Option<u32>,
    pub coolant_spilled: bool,
}

/// One distance-culled frame of live drives for Motion, Physiology, Audio, and HUD alerts.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldBusFrame {
    pub physiology: Vec<PhysiologyDrive>,
    pub motion: Vec<MotionDrive>,
    pub audio: Vec<AudioDrive>,
    /// `(road_id, worst_hour_bin, risk_at_hour_now)` for roads with nonzero danger history.
    pub street_warnings: Vec<(u32, u8, f32)>,
    pub media_posts_recent: usize,
}

/// Stateful coordinator accepting physical incidents and tracking ingestion counters.
#[derive(Clone, Debug)]
pub struct WorldBus {
    pub hero_cap: usize,
    pub incidents_ingested: u64,
}

impl Default for WorldBus {
    fn default() -> Self {
        Self::new()
    }
}

impl WorldBus {
    /// Creates a new bus enforcing [`HERO_CAP`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            hero_cap: HERO_CAP,
            incidents_ingested: 0,
        }
    }

    /// Feeds a physical incident back into Eris: logs a real [`EventId`], applies
    /// trauma/spills, records the danger at the exact current game hour in
    /// [`StreetHourBook`], and spawns a breaking-news [`Meme`] + Eristagram [`FeedPost`].
    pub fn ingest_incident(
        &mut self,
        world: &mut World,
        media: &mut MediaWorld,
        hours: &mut StreetHourBook,
        incident: PhysicalIncident,
    ) -> IncidentReceipt {
        let game_hour = hour(world.now);
        let hour_bin = BadHourMemory::bin_of(game_hour) as u8;
        self.incidents_ingested = self.incidents_ingested.saturating_add(1);

        match incident {
            PhysicalIncident::CarCrumple {
                road,
                place,
                driver,
                other,
                speed_kmh,
                coolant_leaked,
            } => {
                let speed = if speed_kmh.is_finite() {
                    speed_kmh.clamp(0.0, 400.0)
                } else {
                    0.0
                };
                let valid_place = valid_place_or_zero(world, place);
                let town = town_of_place(world, valid_place);
                let safe_driver = resolve_valid_being(world, driver, town);
                let safe_other = other.filter(|&o| (o as usize) < world.beings.len());

                let drunk_bit = if is_living_person(world, safe_driver)
                    && world.who(safe_driver).drunk >= 0.25
                {
                    1i64 << 20
                } else {
                    0
                };
                let n = drunk_bit | ((speed.round() as i64) & 0xF_FFFF);
                let what = if safe_other.is_some() {
                    What::Crashed
                } else {
                    What::CrashedAlone
                };
                let event_id = world.note(what, safe_driver, safe_other, Some(valid_place), 0, n);

                let severity = (0.25 + speed / 120.0).clamp(0.15, 1.0);
                let impact = ((speed - 15.0) / 95.0).clamp(0.0, 0.72);
                if impact > 0.05 {
                    let part = Part::ALL[(event_id as usize) % 3];
                    apply_nonlethal_trauma(world, safe_driver, impact * 0.55, part, event_id);
                    if let Some(o) = safe_other.filter(|&id| is_living_person(world, id)) {
                        apply_nonlethal_trauma(world, o, impact * 0.35, part, event_id);
                    }
                }
                if speed >= 30.0
                    && is_living_person(world, safe_driver)
                    && world.who(safe_driver).car.is_some()
                {
                    world.who_mut(safe_driver).car_broken = true;
                }

                let mut coolant_spilled = false;
                if coolant_leaked {
                    let road_amt = (450.0 + speed * 8.0).min(1800.0);
                    world.spill(
                        Spot::Road(road),
                        Stuff::Coolant,
                        road_amt,
                        event_id,
                        Some(safe_driver),
                    );
                    world.spill(
                        Spot::At(valid_place),
                        Stuff::Coolant,
                        250.0,
                        event_id,
                        Some(safe_driver),
                    );
                    coolant_spilled = true;
                }
                if speed >= 20.0 {
                    let share = (speed / 60.0).clamp(0.3, 1.0);
                    world.spill(
                        Spot::Road(road),
                        Stuff::Oil,
                        1000.0 * share,
                        event_id,
                        Some(safe_driver),
                    );
                    world.spill(
                        Spot::Road(road),
                        Stuff::Glass,
                        750.0 * share,
                        event_id,
                        Some(safe_driver),
                    );
                }

                let street = world.streets.entry(road).or_default();
                street.bad += severity;
                street.event = event_id;
                hours.record_incident(road, game_hour, severity);

                let place_label = place_label(world, valid_place);
                let headline = format!(
                    "Wreck on road {road} near {place_label} at {} km/h{}",
                    speed.round() as u32,
                    if coolant_spilled {
                        " — coolant across lane"
                    } else {
                        ""
                    }
                );
                let (meme_id, feed_post_id) = ensure_news_and_post(
                    world,
                    media,
                    town,
                    event_id,
                    valid_place,
                    is_living_person(world, safe_driver).then_some(safe_driver),
                    headline,
                    "#traffic",
                    Some(road),
                );
                IncidentReceipt {
                    event_id,
                    road_updated: Some(road),
                    hour_bin,
                    meme_id,
                    feed_post_id,
                    coolant_spilled,
                }
            }
            PhysicalIncident::StructureFire {
                place,
                road,
                severity,
            } => {
                let sev = clamp_unit(severity);
                let valid_place = valid_place_or_zero(world, place);
                let town = town_of_place(world, valid_place);
                let actor = resolve_actor_for_place(world, valid_place, town);
                let resolved_road =
                    road.or_else(|| world.land.places.get(valid_place as usize).map(|p| p.road));

                let event_id = world.note(
                    What::Smashed,
                    actor,
                    None,
                    Some(valid_place),
                    0,
                    (sev * 100.0).round() as i64,
                );

                // Witness stress & fear for anyone standing at the burning building.
                let here_people: Vec<Id> = world
                    .land
                    .places
                    .get(valid_place as usize)
                    .map(|p| {
                        p.here
                            .iter()
                            .copied()
                            .filter(|&id| is_living_person(world, id))
                            .collect()
                    })
                    .unwrap_or_default();
                let now_f = f64::from(world.now);
                for pid in here_people {
                    let p = world.who_mut(pid);
                    p.strain.0 = (p.strain.0 + sev * 0.28).clamp(0.0, 1.0);
                    p.memories.keep(event_id, -(sev * 0.75).max(0.25), now_f);
                    world.beings[pid as usize].threads.body = event_id;
                    if sev >= 0.35 && world.beings[pid as usize].act == Act::Sleep {
                        world.beings[pid as usize].act = Act::Idle;
                        world.beings[pid as usize].since = world.now;
                        world.beings[pid as usize].until = world.now;
                        world.alarm(pid, world.now);
                    }
                }

                if let Some(r) = resolved_road {
                    let street = world.streets.entry(r).or_default();
                    street.bad += sev.max(0.15);
                    street.event = event_id;
                    hours.record_incident(r, game_hour, sev.max(0.2));
                }

                let place_label = place_label(world, valid_place);
                let pct = (sev * 100.0).round() as u32;
                let headline = format!("Structure fire reported at {place_label} ({pct}% severity)");
                let (meme_id, feed_post_id) = ensure_news_and_post(
                    world,
                    media,
                    town,
                    event_id,
                    valid_place,
                    is_living_person(world, actor).then_some(actor),
                    headline,
                    "#fire",
                    resolved_road,
                );
                IncidentReceipt {
                    event_id,
                    road_updated: resolved_road,
                    hour_bin,
                    meme_id,
                    feed_post_id,
                    coolant_spilled: false,
                }
            }
            PhysicalIncident::CoolantSpill { place, road, much } => {
                let amount = if much.is_finite() {
                    much.max(0.0)
                } else {
                    0.0
                };
                let valid_place = valid_place_or_zero(world, place);
                let town = town_of_place(world, valid_place);
                let actor = resolve_actor_for_place(world, valid_place, town);
                let resolved_road =
                    road.or_else(|| world.land.places.get(valid_place as usize).map(|p| p.road));

                let event_id = world.note(
                    What::Spilled,
                    actor,
                    None,
                    Some(valid_place),
                    0,
                    Stuff::Coolant as i64,
                );

                let mut coolant_spilled = false;
                if amount >= 0.5 {
                    world.spill(
                        Spot::At(valid_place),
                        Stuff::Coolant,
                        amount,
                        event_id,
                        Some(actor),
                    );
                    if let Some(r) = resolved_road {
                        world.spill(
                            Spot::Road(r),
                            Stuff::Coolant,
                            amount,
                            event_id,
                            Some(actor),
                        );
                    }
                    coolant_spilled = true;
                }

                let road_updated = if coolant_spilled {
                    if let Some(r) = resolved_road {
                        let sev = (amount / 1000.0).clamp(0.15, 0.85);
                        let street = world.streets.entry(r).or_default();
                        street.bad += sev * 0.6;
                        street.event = event_id;
                        hours.record_incident(r, game_hour, sev);
                    }
                    resolved_road
                } else {
                    None
                };

                let place_label = place_label(world, valid_place);
                let headline = format!(
                    "Coolant hazard near {place_label} ({} g spilled)",
                    amount.round() as u32
                );
                let (meme_id, feed_post_id) = ensure_news_and_post(
                    world,
                    media,
                    town,
                    event_id,
                    valid_place,
                    is_living_person(world, actor).then_some(actor),
                    headline,
                    "#hazard",
                    resolved_road,
                );
                IncidentReceipt {
                    event_id,
                    road_updated,
                    hour_bin,
                    meme_id,
                    feed_post_id,
                    coolant_spilled,
                }
            }
            PhysicalIncident::MedicalEmergency {
                who,
                place,
                severity,
            } => {
                let sev = clamp_unit(severity);
                let valid_place = valid_place_or_zero(world, place);
                let town = town_of_place(world, valid_place);
                let safe_who = resolve_valid_being(world, who, town);
                let resolved_road = world.land.places.get(valid_place as usize).map(|p| p.road);

                let part = Part::Leg;
                let event_id = world.note(
                    What::Injured,
                    safe_who,
                    None,
                    Some(valid_place),
                    0,
                    part as i64,
                );

                if is_living_person(world, safe_who) {
                    apply_nonlethal_trauma(world, safe_who, sev.max(0.25), part, event_id);
                }

                if let Some(r) = resolved_road {
                    let street = world.streets.entry(r).or_default();
                    street.bad += sev * 0.5;
                    street.event = event_id;
                    hours.record_incident(r, game_hour, sev.max(0.2));
                }

                let place_label = place_label(world, valid_place);
                let name = if (safe_who as usize) < world.beings.len() {
                    world.name(safe_who)
                } else {
                    "Resident".to_string()
                };
                let headline = format!("Medical emergency involving {name} at {place_label}");
                let (meme_id, feed_post_id) = ensure_news_and_post(
                    world,
                    media,
                    town,
                    event_id,
                    valid_place,
                    is_living_person(world, safe_who).then_some(safe_who),
                    headline,
                    "#ems",
                    resolved_road,
                );
                IncidentReceipt {
                    event_id,
                    road_updated: resolved_road,
                    hour_bin,
                    meme_id,
                    feed_post_id,
                    coolant_spilled: false,
                }
            }
        }
    }
}

/// Builds a distance-culled [`WorldBusFrame`] enforcing `<= HERO_CAP` (`64`) hero actors.
pub fn build_frame(
    world: &World,
    media: &MediaWorld,
    hours: &StreetHourBook,
    active_sessions: &[TalkSession],
    focus_pos: [f32; 2],
    radius_m: f32,
    hour_now: f32,
) -> WorldBusFrame {
    let focus = Vec2::new(
        if focus_pos[0].is_finite() {
            focus_pos[0]
        } else {
            0.0
        },
        if focus_pos[1].is_finite() {
            focus_pos[1]
        } else {
            0.0
        },
    );
    let radius = if radius_m.is_finite() {
        radius_m.max(0.0)
    } else {
        0.0
    };

    // Map live conversation participants for gaze, talking flags, and hero priority.
    let mut talk_map: BTreeMap<Id, (Option<Id>, bool, Option<&TalkSession>)> = BTreeMap::new();
    for session in active_sessions {
        if session.is_done() {
            continue;
        }
        let (speaker, listener) = session.lounge_turn();
        talk_map
            .entry(speaker)
            .or_insert((Some(listener), true, Some(session)));
        talk_map
            .entry(listener)
            .or_insert((Some(speaker), false, None));
    }

    // Distance-cull living beings within `radius`, prioritizing active speakers then closest.
    let mut candidates: Vec<(bool, f32, Id, Vec2)> = world
        .near(focus, radius)
        .into_iter()
        .filter(|&id| (id as usize) < world.beings.len() && world.beings[id as usize].alive)
        .map(|id| {
            let pos = world.position(id);
            let dist_sq = pos.distance_squared(focus);
            let non_hero_talk = !talk_map.contains_key(&id);
            (non_hero_talk, dist_sq, id, pos)
        })
        .collect();
    candidates.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
    candidates.truncate(HERO_CAP);

    let street_warnings = collect_street_warnings(world, hours, hour_now);
    let top_meme = media
        .active_memes
        .iter()
        .filter(|m| matches!(m.kind, MemeKind::News | MemeKind::Rumor | MemeKind::Trend))
        .max_by(|a, b| a.freshness.total_cmp(&b.freshness).then(a.id.cmp(&b.id)));
    let top_outlet_name = top_meme
        .and_then(|m| m.outlet)
        .and_then(|oid| media.outlet(oid))
        .map(|o| o.name.as_str());
    let ctx_bad_hour = street_warnings
        .first()
        .and_then(|&(road, bin, _)| place_on_road(world, road).map(|p| (p, bin)));

    let mut physiology = Vec::with_capacity(candidates.len());
    let mut motion = Vec::with_capacity(candidates.len());
    let mut audio = Vec::new();
    let mut spoke_meme: Option<MemeId> = None;

    for (_, _, id, pos) in &candidates {
        let talk_entry = talk_map.get(id).copied();
        physiology.push(physiology_drive_for(world, *id));
        motion.push(motion_drive_for(world, *id, *pos, talk_entry));

        if let Some((listener, true, Some(session))) = talk_entry
            && audio.len() < HERO_CAP
            && is_living_person(world, *id)
        {
            let register = listener
                .map(|l| register_between(world, *id, l))
                .unwrap_or(Register::Neutral);
            let ctx = LineContext {
                bad_hour: ctx_bad_hour,
                meme_text: top_meme.map(|m| m.line.as_str()),
                outlet_name: top_outlet_name,
                recent_event_text: None,
            };
            let seed = world.seed ^ u64::from(world.now) ^ u64::from(*id);
            let line = realize_line(
                world,
                *id,
                listener,
                session.topic_act(),
                register,
                session.topic_source(),
                &ctx,
                seed,
            );
            if let ClaimSource::Meme(mid) = line.source {
                spoke_meme = Some(mid);
            }
            let interrupt = matches!(line.act, SpeechAct::CallOutDanger { .. })
                || matches!(
                    line.source,
                    ClaimSource::Event(eid)
                        if (eid as usize) < world.book.events.len()
                            && is_interrupt_event(world.book.events[eid as usize].what)
                );
            audio.push(AudioDrive {
                source_id: *id,
                at: [pos.x, pos.y],
                max_hear_m: max_hear_for(&line),
                occluded: is_occluded(world, *id, focus),
                interrupt,
                line,
            });
        }
    }

    // Emit the freshest breaking-news broadcast/radio line when available,
    // prioritizing trauma/crime interrupts over routine rumors at equal freshness.
    let is_meme_interrupt = |m: &crate::living::media::Meme| {
        m.about_event.is_some_and(|eid| {
            (eid as usize) < world.book.events.len()
                && is_interrupt_event(world.book.events[eid as usize].what)
        })
    };
    if let Some(meme) = media
        .active_memes
        .iter()
        .filter(|m| matches!(m.kind, MemeKind::News | MemeKind::Rumor))
        .max_by(|a, b| {
            is_meme_interrupt(a)
                .cmp(&is_meme_interrupt(b))
                .then_with(|| a.freshness.total_cmp(&b.freshness))
                .then_with(|| a.id.cmp(&b.id))
        })
        && audio.len() < HERO_CAP
        && spoke_meme != Some(meme.id)
    {
        let outlet_id = meme.outlet.unwrap_or(OutletId(0));
        let outlet_name = media.outlet(outlet_id).map(|o| o.name.as_str());
        let speaker = meme
            .poster
            .filter(|&id| is_living_person(world, id))
            .or_else(|| {
                candidates
                    .iter()
                    .find(|(_, _, id, _)| is_living_person(world, *id))
                    .map(|(_, _, id, _)| *id)
            })
            .or_else(|| {
                world
                    .people
                    .iter()
                    .copied()
                    .find(|&id| is_living_person(world, id))
            });
        if let Some(speaker_id) = speaker {
            let anchor = meme
                .about_place
                .and_then(|p| world.land.places.get(p as usize))
                .map(|pl| [pl.pos.x, pl.pos.y])
                .unwrap_or([focus.x, focus.y]);
            let ctx = LineContext {
                bad_hour: ctx_bad_hour,
                meme_text: Some(&meme.line),
                outlet_name,
                recent_event_text: None,
            };
            let line = realize_line(
                world,
                speaker_id,
                None,
                SpeechAct::NewsHeadline {
                    meme: meme.id,
                    outlet: outlet_id,
                },
                Register::Authority,
                ClaimSource::Meme(meme.id),
                &ctx,
                world.seed ^ u64::from(meme.id.0).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            let interrupt = meme
                .about_event
                .is_some_and(|eid| {
                    (eid as usize) < world.book.events.len()
                        && is_interrupt_event(world.book.events[eid as usize].what)
                });
            audio.push(AudioDrive {
                source_id: speaker_id,
                at: anchor,
                max_hear_m: 42.0,
                occluded: false,
                interrupt,
                line,
            });
        }
    }

    let today = world.now / DAY;
    let media_posts_recent = media
        .feed
        .iter()
        .filter(|p| today.saturating_sub(p.day) <= RECENT_MEDIA_DAYS)
        .count();

    WorldBusFrame {
        physiology,
        motion,
        audio,
        street_warnings,
        media_posts_recent,
    }
}

/// Deterministic FNV-1a 64-bit checksum over core `(World, MediaWorld, StreetHourBook)` state
/// for `M3` lockstep multiplayer verification.
pub fn state_checksum(world: &World, media: &MediaWorld, hours: &StreetHourBook) -> u64 {
    let mut h = Fnv1a64::new();
    h.u32(world.now);

    h.usize(world.beings.len());
    for (idx, b) in world.beings.iter().enumerate() {
        h.u8(u8::from(b.alive));
        h.u32(b.at);
        hash_act(&mut h, b.act);
        h.f32(b.hunger);
        h.f32(b.health);
        h.f32(b.tired);
        h.usize(b.on.len());
        for sm in &b.on {
            h.u8(sm.stuff as u8);
            h.f32(sm.much);
            h.u32(sm.event);
        }
        if let Soul::Person(pi) = b.soul
            && let Some(p) = world.folk.get(pi as usize)
        {
            h.u32(idx as u32);
            h.i64(p.money);
            h.u32(p.larder);
            h.f32(p.strain.0);
            h.f32(p.drunk);
            h.u32(p.heart.partner.unwrap_or(u32::MAX));
            h.u8(u8::from(p.heart.cross));
            h.u8(u8::from(p.car_broken));
            h.usize(p.injuries.len());
            for inj in &p.injuries {
                h.u8(inj.part() as u8);
                h.f32(inj.bad);
            }
        }
    }

    h.usize(world.markets.len());
    for m in &world.markets {
        h.f32(m.food);
        h.f32(m.price);
        h.f32(m.eaten);
        h.u8(u8::from(m.open_road));
        h.u32(m.dear);
        for &w in &m.wage {
            h.f32(w);
        }
    }

    h.usize(world.book.events.len());
    for (eid, ev) in world.book.events.numbered() {
        h.u32(eid);
        h.u32(ev.when);
        h.u32(ev.what as u32);
        h.u32(ev.who);
        h.u32(ev.other.unwrap_or(u32::MAX));
        h.u32(ev.place.unwrap_or(u32::MAX));
        h.i64(ev.n);
    }

    h.usize(world.streets.len());
    for (&road, st) in &world.streets {
        h.u32(road);
        h.f32(st.bad);
    }

    h.usize(world.lying.len());
    for (spot, piles) in &world.lying {
        match *spot {
            Spot::At(p) => {
                h.u8(0);
                h.u32(p);
            }
            Spot::Road(r) => {
                h.u8(1);
                h.u32(r);
            }
        }
        h.usize(piles.len());
        for pile in piles {
            h.u8(pile.stuff as u8);
            h.f32(pile.much);
            h.u32(pile.event);
        }
    }

    h.i64(media.total_tills());
    h.usize(media.active_memes.len());
    for m in &media.active_memes {
        h.u32(m.id.0);
        h.u8(m.kind as u8);
        h.u32(m.about_event.unwrap_or(0));
        h.u32(m.exposures);
        h.u32(m.shares);
        h.u32(m.mocks);
        h.u8(u8::from(m.exposed_scandal));
    }
    h.usize(media.feed.len());
    for post in &media.feed {
        h.u32(post.id);
        h.u32(post.meme_id.0);
        h.u32(post.about_event.unwrap_or(0));
        h.u32(post.likes);
        h.u32(post.shares);
    }

    h.usize(hours.len());
    for (road, mem) in hours.iter() {
        if let Some((bin, score)) = mem.worst_bin() {
            h.u32(road);
            h.u8(bin as u8);
            h.f32(score);
        }
    }

    h.finish()
}

// ---- internal helpers ----

struct Fnv1a64(u64);

impl Fnv1a64 {
    #[inline]
    const fn new() -> Self {
        Self(FNV1A_OFFSET)
    }

    #[inline]
    fn bytes(&mut self, data: &[u8]) {
        for &b in data {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(FNV1A_PRIME);
        }
    }

    #[inline]
    fn u8(&mut self, v: u8) {
        self.bytes(&[v]);
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }

    #[inline]
    fn i64(&mut self, v: i64) {
        self.bytes(&v.to_le_bytes());
    }

    #[inline]
    fn usize(&mut self, v: usize) {
        self.bytes(&(v as u64).to_le_bytes());
    }

    #[inline]
    fn f32(&mut self, v: f32) {
        let bits = if v == 0.0 {
            0.0f32.to_bits()
        } else if v.is_nan() {
            0x7fc0_0000
        } else {
            v.to_bits()
        };
        self.u32(bits);
    }

    #[inline]
    const fn finish(self) -> u64 {
        self.0
    }
}

fn hash_act(h: &mut Fnv1a64, act: Act) {
    match act {
        Act::Idle => h.u8(0),
        Act::Sleep => h.u8(1),
        Act::Eat => h.u8(2),
        Act::EatOut => h.u8(3),
        Act::Shop => h.u8(4),
        Act::Work => h.u8(5),
        Act::SeekWork => h.u8(6),
        Act::Ask(id) => {
            h.u8(7);
            h.u32(id);
        }
        Act::Soup => h.u8(8),
        Act::Bar => h.u8(9),
        Act::Visit(id) => {
            h.u8(10);
            h.u32(id);
        }
        Act::Wash => h.u8(11),
        Act::Toilet => h.u8(12),
        Act::Cards => h.u8(13),
        Act::Circle(c) => {
            h.u8(14);
            h.u32(c);
        }
        Act::Picket => h.u8(15),
        Act::Party(id) => {
            h.u8(16);
            h.u32(id);
        }
        Act::Along(id) => {
            h.u8(17);
            h.u32(id);
        }
        Act::Meet(id) => {
            h.u8(18);
            h.u32(id);
        }
        Act::Date(id) => {
            h.u8(19);
            h.u32(id);
        }
        Act::Mourn(id) => {
            h.u8(20);
            h.u32(id);
        }
        Act::Study => h.u8(21),
        Act::Make => h.u8(22),
        Act::Park => h.u8(23),
        Act::Fish => h.u8(24),
        Act::Steal => h.u8(25),
        Act::Mug => h.u8(26),
        Act::Burgle => h.u8(27),
        Act::SellCar => h.u8(28),
        Act::BuyCar => h.u8(29),
        Act::FindHome => h.u8(30),
        Act::Heal => h.u8(31),
        Act::Jail => h.u8(32),
        Act::Answer(c) => {
            h.u8(33);
            h.u32(c);
        }
        Act::Patrol => h.u8(34),
        Act::Drink => h.u8(35),
        Act::Graze => h.u8(36),
        Act::Forage => h.u8(37),
        Act::Hunt => h.u8(38),
        Act::Mouse => h.u8(39),
        Act::Catch => h.u8(40),
        Act::Carcass(c) => {
            h.u8(41);
            h.u32(c);
        }
        Act::Bins => h.u8(42),
        Act::Hens => h.u8(43),
        Act::Nose => h.u8(44),
        Act::Bowl => h.u8(45),
        Act::Roam => h.u8(46),
        Act::Rest => h.u8(47),
    }
}

fn physiology_drive_for(world: &World, id: Id) -> PhysiologyDrive {
    let b = &world.beings[id as usize];
    if world.is_person(id) {
        let p = world.who(id);
        let feels = world.feels(id);
        let tired = b.tired.clamp(0.0, 1.3);
        let health = b.health.clamp(0.0, 1.0);
        let strain = p.strain.0.clamp(0.0, 1.0);
        let drunk = p.drunk.clamp(0.0, 1.0);
        let max_injury = p
            .injuries
            .iter()
            .fold(0.0f32, |m, inj| m.max(inj.bad.clamp(0.0, 1.0)));
        let blood_smear: f32 = b
            .on
            .iter()
            .filter(|s| s.stuff == Stuff::Blood)
            .map(|s| s.much)
            .sum();

        let (hr_bias, base_exertion): (f32, f32) = match b.act {
            Act::Sleep => (-0.18, 0.0),
            Act::Rest | Act::Mourn(_) | Act::Study => (-0.05, 0.02),
            Act::Work | Act::Fish | Act::Forage | Act::Make | Act::Picket => (0.12, 0.25),
            Act::Hunt | Act::Mug | Act::Burgle | Act::Steal | Act::Answer(_) => (0.30, 0.55),
            Act::Party(_) | Act::Bar => (0.08, 0.18),
            Act::Patrol | Act::Along(_) | Act::Date(_) | Act::Meet(_) => (0.06, 0.12),
            Act::Heal | Act::Jail => (0.0, 0.0),
            _ => (0.0, 0.05),
        };
        let walk_bonus: f32 = if b.trip.as_ref().is_some_and(|t| t.mode == Mode::Walk) {
            0.12
        } else {
            0.0
        };
        let exertion = (base_exertion + walk_bonus).clamp(0.0, 1.0);
        let pain = feels
            .pain
            .max(max_injury * 0.85)
            .max((0.6 - health).max(0.0) * 0.9)
            .clamp(0.0, 1.0);
        let adrenaline = (feels.afraid * 0.65
            + feels.angry * 0.45
            + feels.surprised * 0.50
            + pain * 0.35
            + strain * 0.20
            + exertion * 0.25
            + max_injury * 0.25)
            .clamp(0.0, 1.0);
        let blood_loss_hint =
            ((1.0 - health) * 0.65 + max_injury * 0.35 + (blood_smear / 600.0).min(0.25))
                .clamp(0.0, 1.0);
        let fatigue = (tired.clamp(0.0, 1.0) * 0.72
            + strain * 0.20
            + (1.0 - health) * 0.25
            + drunk * 0.15)
            .clamp(0.0, 1.0);
        let target_hr_bpm = (66.0
            + hr_bias * 55.0
            + adrenaline * 78.0
            + pain * 34.0
            + exertion * 36.0
            + drunk * 12.0
            + strain * 14.0
            + (1.0 - health) * 18.0)
            .clamp(44.0, 198.0);
        let breath_rate = (13.0
            + hr_bias * 4.0
            + adrenaline * 14.0
            + pain * 6.0
            + exertion * 10.0
            + fatigue * 4.0
            + blood_loss_hint * 6.0)
            .clamp(8.0, 44.0);
        let sweat = (adrenaline * 0.45
            + exertion * 0.55
            + pain * 0.35
            + strain * 0.18
            + (1.0 - health) * 0.15
            + drunk * 0.12)
            .clamp(0.0, 1.0);

        PhysiologyDrive {
            id,
            target_hr_bpm,
            adrenaline,
            breath_rate,
            sweat,
            fatigue,
            pain,
            blood_loss_hint,
        }
    } else {
        let fear_peak = b.fear.iter().fold(0.0f32, |m, &(_, f)| m.max(f)).clamp(0.0, 1.0);
        let exertion = match b.act {
            Act::Hunt | Act::Catch | Act::Mouse => 0.7,
            Act::Roam | Act::Forage | Act::Bins | Act::Hens => 0.3,
            Act::Rest | Act::Sleep => 0.0,
            _ => 0.12,
        };
        let pain = (1.0 - b.health.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let adrenaline = (fear_peak * 0.85 + exertion * 0.45).clamp(0.0, 1.0);
        let fatigue = b.tired.clamp(0.0, 1.0);
        PhysiologyDrive {
            id,
            target_hr_bpm: (72.0 + adrenaline * 90.0 + pain * 30.0 + exertion * 32.0)
                .clamp(40.0, 210.0),
            adrenaline,
            breath_rate: (16.0 + adrenaline * 18.0 + exertion * 10.0 + pain * 6.0)
                .clamp(8.0, 56.0),
            sweat: (adrenaline * 0.35 + exertion * 0.35).clamp(0.0, 1.0),
            fatigue,
            pain,
            blood_loss_hint: pain,
        }
    }
}

fn motion_drive_for(
    world: &World,
    id: Id,
    pos: Vec2,
    talk_entry: Option<(Option<Id>, bool, Option<&TalkSession>)>,
) -> MotionDrive {
    let b = &world.beings[id as usize];
    let (feels, impairment, duo) = if world.is_person(id) {
        let p = world.who(id);
        let leg = p.hampered(Part::Leg).clamp(0.0, 1.0);
        let arm = p.hampered(Part::Arm).clamp(0.0, 1.0);
        let back = p.hampered(Part::Back).clamp(0.0, 1.0);
        let balance = (p.drunk * 0.70
            + leg * 0.35
            + p.hampered(Part::Eye) * 0.25
            + (b.tired - 0.6).max(0.0) * 0.40
            + (0.6 - b.health).max(0.0) * 0.50)
            .clamp(0.0, 1.0);
        (
            world.feels(id).all(),
            [leg, arm, back, balance],
            duo_intent_for(world, id),
        )
    } else {
        let hurt = 1.0 - b.health.clamp(0.0, 1.0);
        let balance = (hurt * 0.6 + (b.tired - 0.7).max(0.0) * 0.3).clamp(0.0, 1.0);
        ([0.0; 7], [hurt * 0.7, 0.0, hurt * 0.3, balance], None)
    };

    let (look_at, talks) = match talk_entry {
        Some((target, is_talking, _)) => (target, is_talking),
        None => {
            let fallback_look = duo.map(|(_, partner)| partner).or(match b.act {
                Act::Ask(o)
                | Act::Visit(o)
                | Act::Along(o)
                | Act::Meet(o)
                | Act::Date(o)
                | Act::Party(o)
                    if o != id =>
                {
                    Some(o)
                }
                _ => None,
            });
            (fallback_look, false)
        }
    };

    MotionDrive {
        id,
        at: [pos.x, pos.y],
        act: b.act,
        feels,
        impairment,
        duo,
        look_at,
        talks,
    }
}

fn duo_intent_for(world: &World, id: Id) -> Option<(DuoIntent, Id)> {
    let b = &world.beings[id as usize];
    if let Some(partner) = world.partner(id)
        && is_living_person(world, partner)
    {
        let pb = &world.beings[partner as usize];
        if b.trip.is_none() && pb.trip.is_none() && b.at == pb.at {
            let h = world.who(id).heart;
            let intent = if h.cross {
                Close::Argue
            } else if b.act == Act::Sleep && pb.act == Act::Sleep {
                Close::Asleep
            } else if matches!(b.act, Act::Mourn(_)) || matches!(pb.act, Act::Mourn(_)) {
                Close::Comfort
            } else if matches!(b.act, Act::Party(_)) {
                Close::Dance
            } else if matches!(b.act, Act::Date(_)) {
                if h.kissed && h.bond > 0.6 {
                    Close::Kiss
                } else {
                    Close::HoldHands
                }
            } else if world.live_together(id, partner) && matches!(b.act, Act::Rest | Act::Idle) {
                Close::Cuddle
            } else if h.bond > 0.35 {
                Close::HoldHands
            } else {
                return None;
            };
            return Some((DuoIntent::from(intent), partner));
        }
    }
    if let Act::Date(other) = b.act
        && other != id
        && is_living_person(world, other)
    {
        return Some((DuoIntent::HoldHands, other));
    }
    None
}

fn collect_street_warnings(
    _world: &World,
    hours: &StreetHourBook,
    hour_now: f32,
) -> Vec<(u32, u8, f32)> {
    let mut warnings = Vec::new();
    for (road, mem) in hours.iter() {
        if let Some((worst_bin, worst_score)) = mem.worst_bin()
            && worst_score > 0.0
        {
            warnings.push((road, worst_bin as u8, mem.risk_at(hour_now).clamp(0.0, 1.0)));
        }
    }
    warnings.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
    warnings
}

#[allow(clippy::too_many_arguments)]
fn ensure_news_and_post(
    world: &World,
    media: &mut MediaWorld,
    town: u16,
    event_id: EventId,
    place: PlaceId,
    author: Option<Id>,
    headline: String,
    tag: &str,
    road: Option<u32>,
) -> (Option<MemeId>, Option<u32>) {
    let _ingested_count = media.ingest_world_events(world, 16).len();
    debug_assert!(_ingested_count <= 16);
    let town_slug = world
        .land
        .towns
        .get(town as usize)
        .map_or("town", |t| t.name.as_str());
    let caption = match road {
        Some(r) => format!("{headline} (road {r}) {tag} #{town_slug}"),
        None => format!("{headline} {tag} #{town_slug}"),
    };

    let mut meme_id = media
        .active_memes
        .iter_mut()
        .find(|m| m.about_event == Some(event_id))
        .map(|m| {
            m.kind = MemeKind::News;
            m.line = headline.clone();
            m.freshness = 1.0;
            m.reach = m.reach.max(0.65);
            m.id
        });

    if meme_id.is_none() {
        let outlet_id = media
            .outlets
            .iter()
            .find(|o| o.town == town && o.kind == OutletKind::Eristagram)
            .or_else(|| {
                media
                    .outlets
                    .iter()
                    .find(|o| o.town == town && o.kind == OutletKind::Radio)
            })
            .or_else(|| media.outlets.iter().find(|o| o.town == town))
            .map(|o| o.id);

        if let Some(oid) = outlet_id
            && let Some(line) = media.news_bulletin(world, oid)
            && let SpeechAct::NewsHeadline { meme, .. } = line.act
            && let Some(m) = media.active_memes.iter_mut().find(|m| m.id == meme)
        {
            m.about_event = Some(event_id);
            m.about_place = Some(place);
            m.poster = author;
            m.line = headline.clone();
            m.valence = -0.45;
            m.freshness = 1.0;
            m.reach = m.reach.max(0.65);
            meme_id = Some(meme);
        } else {
            let next_mid = MemeId(
                media
                    .active_memes
                    .iter()
                    .map(|m| m.id.0)
                    .max()
                    .unwrap_or(0)
                    .saturating_add(1)
                    .max(1),
            );
            media.active_memes.push(Meme {
                id: next_mid,
                kind: MemeKind::News,
                outlet: outlet_id,
                poster: author,
                about_event: Some(event_id),
                about_place: Some(place),
                line: headline,
                bias: Default::default(),
                valence: -0.45,
                reach: 0.70,
                freshness: 1.0,
                peak_cool: 0.25,
                age_bucket: 0.50,
                paid_by: None,
                exposures: 0,
                shares: 0,
                mocks: 0,
                mutated_from: None,
                exposed_scandal: false,
            });
            meme_id = Some(next_mid);
        }
    }

    let mut feed_post_id = media
        .feed
        .iter_mut()
        .find(|p| p.about_event == Some(event_id))
        .map(|p| {
            p.caption = caption.clone();
            p.id
        });

    if feed_post_id.is_none()
        && let Some(mid) = meme_id
    {
        let next_pid = media
            .feed
            .iter()
            .map(|p| p.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1)
            .max(1);
        media.feed.push(FeedPost {
            id: next_pid,
            town,
            meme_id: mid,
            author,
            about_event: Some(event_id),
            about_place: Some(place),
            caption,
            day: world.now / DAY,
            likes: 0,
            shares: 0,
            mock_comments: 0,
        });
        let count = media.feed.iter().filter(|p| p.town == town).count();
        if count > MAX_FEED_POSTS_PER_TOWN
            && let Some(idx) = media.feed.iter().position(|p| p.town == town)
        {
            media.feed.remove(idx);
        }
        feed_post_id = Some(next_pid);
    }

    (meme_id, feed_post_id)
}

fn apply_nonlethal_trauma(world: &mut World, id: Id, sev: f32, part: Part, event_id: EventId) {
    if !is_living_person(world, id) {
        return;
    }
    let dmg = (sev * 0.55).min((world.beings[id as usize].health - 0.12).max(0.0));
    world.beings[id as usize].health = (world.beings[id as usize].health - dmg).max(0.12);
    world.beings[id as usize].threads.body = event_id;
    // Physical trauma jolts a sleeping person awake so Eris `feels()` reports shock/pain immediately.
    if sev >= 0.20 && world.beings[id as usize].act == Act::Sleep {
        world.beings[id as usize].act = Act::Idle;
        world.beings[id as usize].since = world.now;
        world.beings[id as usize].until = world.now;
        world.alarm(id, world.now);
    }
    let now = world.now;
    let p = world.who_mut(id);
    p.strain.0 = (p.strain.0 + sev * 0.25).clamp(0.0, 1.0);
    if sev >= 0.22 {
        let wound = crate::living::wounds::Wound::ALL
            .iter()
            .copied()
            .find(|w| w.facts().part == part)
            .unwrap_or(crate::living::wounds::Wound::ALL[0]);
        let mut injury = Injury::new(wound, (id & 1) == 1, now, event_id);
        injury.bad = sev.clamp(0.22, 1.0);
        injury.stays = if sev > 0.75 { sev * 0.30 } else { 0.0 };
        if p.injuries.len() < MAX_INCIDENT_INJURIES {
            p.injuries.push(injury);
        } else if let Some(weakest) = p
            .injuries
            .iter_mut()
            .min_by(|a, b| a.bad.total_cmp(&b.bad))
            && weakest.bad < injury.bad
        {
            *weakest = injury;
        }
    }
}

#[inline]
fn clamp_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn is_living_person(world: &World, id: Id) -> bool {
    world
        .beings
        .get(id as usize)
        .is_some_and(|b| b.alive && matches!(b.soul, Soul::Person(_)))
}

#[inline]
fn valid_place_or_zero(world: &World, place: PlaceId) -> PlaceId {
    if (place as usize) < world.land.places.len() {
        place
    } else {
        0
    }
}

#[inline]
fn town_of_place(world: &World, place: PlaceId) -> u16 {
    world
        .land
        .places
        .get(place as usize)
        .map_or(0, |p| p.town)
}

#[inline]
fn place_label(world: &World, place: PlaceId) -> String {
    let raw = world.place_name(Some(place));
    if raw.is_empty() {
        format!("place {place}")
    } else {
        raw
    }
}

fn resolve_valid_being(world: &World, id: Id, town: u16) -> Id {
    if (id as usize) < world.beings.len() {
        return id;
    }
    world
        .people
        .iter()
        .copied()
        .find(|&pid| world.beings.get(pid as usize).is_some_and(|b| b.town == town))
        .unwrap_or(0)
}

fn resolve_actor_for_place(world: &World, place: PlaceId, town: u16) -> Id {
    if let Some(boss) = world
        .firm(place)
        .and_then(|f| f.boss)
        .filter(|&id| is_living_person(world, id))
    {
        return boss;
    }
    if let Some(here) = world
        .land
        .places
        .get(place as usize)
        .and_then(|p| p.here.iter().copied().find(|&id| is_living_person(world, id)))
    {
        return here;
    }
    world
        .people
        .iter()
        .copied()
        .find(|&id| is_living_person(world, id) && world.beings[id as usize].town == town)
        .or_else(|| world.people.first().copied())
        .unwrap_or(0)
}

fn place_on_road(world: &World, road: u32) -> Option<PlaceId> {
    world
        .land
        .places
        .iter()
        .enumerate()
        .find(|(_, p)| p.road == road)
        .map(|(i, _)| i as PlaceId)
}

fn max_hear_for(line: &SpeakLine) -> f32 {
    (10.0 + line.volume.clamp(0.4, 1.4) * 14.0).clamp(12.0, 32.0)
}

fn is_occluded(world: &World, id: Id, focus: Vec2) -> bool {
    let b = &world.beings[id as usize];
    if b.trip.is_some() {
        return false;
    }
    let Some(place) = world.land.places.get(b.at as usize) else {
        return false;
    };
    if place.kind.open_air() {
        return false;
    }
    place.pos.distance(focus) > place.size + 4.0
}
