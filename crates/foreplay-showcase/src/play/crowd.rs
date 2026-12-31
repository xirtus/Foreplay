//! Passers-by: extra walkers on the town streets, the harbour boardwalk and
//! the surf beach, using the townsfolk's character models through the
//! public [`Hero`] API (no changes to the hero or the RPG people).
//!
//! Each walker picks a destination among the island's public places
//! ([`Places`]: plaza, harbour, boardwalk, surf beach, bakery, church),
//! routes there over the townsfolk's walk network ([`NavGraph::route`]),
//! walks it at its own pace, lingers a moment and picks the next. They step
//! aside for each other and for the player, and stop for cars. When Eris finds
//! that one is thirsty, tired or alone near something that helps
//! ([`super::stands`]), they go and use it, then walk on. Bodies are
//! built on a worker thread; distant walkers are posed less often (every
//! frame within 30 m, every third to 80 m, hidden beyond 110 m).
//!
//! With [`Crowd::live_here`] they are people of the hill town instead: Eris's
//! living world ([`super::lives`]) says when each works, eats, sleeps and meets
//! whom, and where; only on the plaza with time to spare do they look for
//! something to do as above. What they do about the player is in `crowd/street.rs`: raise a gun,
//! point it at somebody, walk behind them, or press E beside them to say hello.

mod blows;
mod street;

use self::street::Street;
use super::band;
use super::brawl::{gives_way, Brawl, Fighter};
use super::court::Baller;
use super::crutches::Pair;
use super::dancers::Couple;
use super::game::DT;
use super::hero::anim::Held;
use super::hero::build::Detail;
use super::hero::Hero;
use super::lives::{Aim, Lives};
use super::marks::Mark;
use super::people::{Clothed, GamePerson, Laid, Tresses, FAR_HAIR, HAIR, TOWN};
use super::wardrobe;
use super::ragdoll::{Hit, Physique};
use super::rpg::content::{roster, Place};
use super::rpg::nav::NavGraph;
use super::rpg::npc::Places;
use super::stands::{Hands, Spot, Stands, COMPANY};
use super::voices::{VoiceCast, help_cry, pain_cry, Heard, Lines, SpeechIntent, Voice};
use super::{DynDraw, TexturedDraw};
use crate::layout::{Layout, RoadKind};
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_people::{FaceMuscles, Mover, Partner, Person, PersonRecipe, Side, Style};
use foreplay_eris::cast::{Deed, Social, Who};
use foreplay_eris::inner::Feels;
use foreplay_eris::living::land::PlaceId;
use foreplay_eris::living::life::Mode;
use foreplay_gameplay::{AnimState, AvatarMode, WorldQuery};
use foreplay_motion::database::Database;
use foreplay_motion::choice::{Chooser, Move, Senses, Word};
use foreplay_motion::duo::{Build as DuoBuild, Duo, Kind as DuoKind, Place as DuoPlace, Together};
use foreplay_motion::mood::Bearing;
use foreplay_motion::reflex::{Aches, Wits};
use foreplay_audio::{
    CrowdMoodHistogram, IslandSoundscape, LiveContourStreamer, MAX_ACTIVE_VOICES,
    PULSE_SOURCE_RECORDED, PULSE_SOURCE_STREAMING, VoiceEffort, VoicePrewarmer, VoiceStreamCache,
    VoiceWireCodec, voice_cache_key,
};
use foreplay_eris::acoustic::{ALERT_AUDIBILITY_THRESHOLD, DEFAULT_AMBIENT_DB};
use foreplay_eris::cast::Ground;
use foreplay_motion::face_instinct::FaceMuscleState;
use foreplay_motion::feeling::Felt;
use foreplay_persona::{
    CrowdMoodSample, Delivery, StreamingNpcVoice, Utterance, VoiceCue, When,
    cue_phrase_and_timeline, text_to_viseme_timeline,
};
use std::sync::{mpsc, Arc, Mutex, OnceLock, PoisonError};
use crate::workers::Away;

/// Walkers at once.
pub const CROWD: usize = 8;

/// As many as `FP_CROWD` says, [`CROWD`] without it.
pub fn size() -> usize {
    static SIZE: OnceLock<usize> = OnceLock::new();
    *SIZE.get_or_init(|| std::env::var("FP_CROWD").ok().and_then(|n| n.parse().ok()).unwrap_or(CROWD).clamp(2, 64))
}

/// Model files for the passers-by (the townsfolk models the named NPCs do
/// not wear, then repeats with other proportions).
const FILES: [&str; 8] = [
    "npcs/Rigged Man in Swim Trunks.glb",
    "npcs/summer_girl_rigged.glb",
    "npcs/tropical_girl_rigged.glb",
    "npcs/Rigged Senior Man.glb",
    "npcs/SwimmerRigged.glb",
    "npcs/Meshy_AI_Beach_Heiress_Rigged_20261217_animate.glb",
    "npcs/Casual Woman Rigged.glb",
    "npcs/hawaiian_shirt_man_rigged.glb",
];

#[derive(Debug, Clone)]
pub struct Walker {
    pub pos: Vec3,
    pub yaw: f32,
    pub speed: f32,
    pace: f32,
    route: Vec<Vec2>,
    leg: usize,
    linger: f32,
    /// Seconds until they try again after bumping into something.
    stuck: f32,
    /// How often they bumped into something since the last bit of their way.
    tries: u8,
    rng: u64,
    roster: usize,
    /// Who they are to Eris.
    who: Who,
    /// The thing they are on their way to or at.
    errand: Option<Errand>,
    /// On the way to a game of basketball, or in it: since when, how long.
    game: Option<Game>,
    /// Which kind of movement they are in.
    body: Chooser,
    /// Down after a fall: where, and which way they face.
    lies: Option<(Vec3, f32)>,
    /// Previous-frame lying state so 3D falls report `How::Fall` once on transition.
    was_lying: bool,
    /// Cooldown seconds before another 3D fall accident can trigger.
    fall_cool: f32,
    /// Real-time shock reaction after witnessing a nearby car hit or brawl.
    shock: Option<WitnessShock>,
    /// What the living town has them do, and what their route leads to.
    aim: Option<Aim>,
    goal: Option<Aim>,
    /// Where it hurts: they limp, and hold what is sore.
    aches: Aches,
    /// How badly they are, 0 to 1: it drains the colour from them.
    pale: f32,
    /// What their injuries leave on their skin.
    marks: Vec<Mark>,
    /// The arm that hangs in a sling, `true` for the left.
    sling: Option<bool>,
    /// The leg that takes no weight, `true` for the left: they go on crutches.
    spares: Option<bool>,
    /// Behind the door of this place, where nobody sees them.
    pub inside: Option<PlaceId>,
    /// While they are inside a clinic: the bed of the hospital they lie in, and since when.
    bed: Option<(Spot, f32)>,
}

#[derive(Debug, Clone, Copy)]
struct Game {
    at_it: Option<(f32, f32)>,
}

#[derive(Debug, Clone, Copy)]
struct Errand {
    spot: Spot,
    /// Since they began to use it, and how long it will take.
    at_it: Option<(f32, f32)>,
}

#[derive(Debug, Clone, Copy)]
struct WitnessShock {
    at: Vec3,
    until: f32,
    strong: f32,
}

impl Walker {
    fn shock_feels(&self, now: f32) -> Feels {
        let Some(s) = self.shock else { return Feels::CALM };
        let left = (s.until - now).max(0.0);
        if left <= 0.0 {
            return Feels::CALM;
        }
        let fade = (left / 3.0).clamp(0.0, 1.0);
        Feels {
            surprised: (s.strong * fade).clamp(0.0, 1.0),
            afraid: (0.85 * s.strong * fade).clamp(0.0, 1.0),
            ..Feels::CALM
        }
    }

    fn rand(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / 16_777_216.0
    }

    /// What they are up to, for tests.
    #[cfg(test)]
    pub fn doing(&self) -> String {
        format!("{:?} goal {:?} leg {} of {:?} linger {:.1} tries {} errand {:?}", self.aim, self.goal, self.leg, self.route, self.linger, self.tries, self.errand)
    }

    /// The same person as they lie in the hospital.
    fn abed(&self) -> Option<Self> {
        let (spot, since) = self.bed?;
        Some(Self { pos: spot.at, yaw: spot.yaw, speed: 0.0, errand: Some(Errand { spot, at_it: Some((since, f32::INFINITY)) }), game: None, inside: None, route: Vec::new(), ..self.clone() })
    }

    /// They are at a thing, and not on the way to it.
    pub fn sits(&self) -> bool {
        self.errand.is_some_and(|e| e.at_it.is_some())
    }

    pub fn anim(&self) -> AnimState {
        let fwd = Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos());
        AnimState { mode: AvatarMode::Walk, pos: self.pos, yaw: self.yaw, velocity: fwd * self.speed, speed: self.speed, grounded: true, action: -1.0, ..Default::default() }
    }
}

struct Lod {
    draws: Vec<DynDraw>,
    textured: Vec<TexturedDraw>,
    at: (Vec3, f32),
}

impl Lod {
    /// The pose, moved to where they are now.
    fn draws_at(&self, pos: Vec3, yaw: f32) -> Vec<DynDraw> {
        let old = Mat4::from_rotation_translation(Quat::from_rotation_y(self.at.1), self.at.0);
        let by = Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), pos) * old.inverse();
        self.draws.iter().map(|d| DynDraw { skin: None, mesh: d.mesh.clone(), model: by * d.model }).collect()
    }
}

/// Bounded in-memory LRU cache capacity for pre-warmed `FPVS1` streams.
const PREWARM_CACHE_ENTRIES: usize = 32;
/// Maximum approaching meeting lines warmed per tick.
const MAX_PREWARM_PER_TICK: usize = 2;
/// Sample rate used for pre-warmed `FPVS1` streams.
const PREWARM_SAMPLE_RATE: u32 = 48_000;

/// Minimal [`Ground`] adapter exposing [`super::combat::raycast::line_of_sight`]
/// to Eris closed-loop acoustic perception.
struct QueryGround<'a> {
    world: &'a dyn WorldQuery,
    time: f32,
}

impl Ground for QueryGround<'_> {
    fn sees(&self, from: Vec3, to: Vec3) -> bool {
        super::combat::raycast::line_of_sight(self.world, from, to, self.time)
    }
}

fn blend_stream_face(recorded: Option<Felt>, streaming: Option<FaceMuscleState>) -> Option<Felt> {
    match (recorded, streaming) {
        (Some(mut felt), Some(sf)) => {
            for (dst, src) in felt.face.values.iter_mut().zip(&sf.values) {
                if src.abs() > dst.abs() {
                    *dst = *src;
                }
            }
            Some(felt)
        }
        (Some(felt), None) => Some(felt),
        (None, Some(sf)) => Some(Felt { face: sf, head: [0.0; 3] }),
        (None, None) => None,
    }
}

/// Active vocal effort corresponding to a decoupled [`VoiceCue::effort_hint`].
const fn cue_voice_effort(cue: VoiceCue) -> VoiceEffort {
    match cue.effort_hint() {
        0 => VoiceEffort::Whisper,
        1 => VoiceEffort::Conversational,
        2 => VoiceEffort::Shouting,
        _ => VoiceEffort::Sung,
    }
}

pub struct Crowd {
    /// Skin and clothes are laid beside the game, and seen a picture later.
    pub aside: bool,
    pub walkers: Vec<Walker>,
    /// Persona people bodies (plugin `persona-people`), built on a worker.
    people: Vec<Option<PersonBody>>,
    people_rx: Option<mpsc::Receiver<(usize, Comes)>>,
    /// As long as this is here, somebody waits for clothes.
    waits: Arc<()>,
    heroes: Vec<Option<Hero>>,
    lods: Vec<Option<Lod>>,
    rx: Option<mpsc::Receiver<(usize, Hero)>>,
    nav: Arc<NavGraph>,
    places: Arc<Places>,
    frame: u64,
    /// What there is to use in town.
    pub stands: Stands,
    /// The hour of the day, for Eris.
    pub hour: f32,
    /// Two who dance to [`Stands::music`], and when the next may.
    couple: Option<Couple>,
    rests: f32,
    /// Pairs meeting face-to-face under Eris [`Deed::Meet`], driven by [`Duo`].
    meetings: Vec<Meeting>,
    /// The living town they belong to.
    pub lives: Option<Lives>,
    /// Who fights whom now.
    fights: Vec<Fight>,
    /// Those whom a car has hit, until they stand again.
    downs: Vec<Down>,
    /// What bodies move on in a fight.
    moves: Option<Arc<Database>>,
    /// The beds of the hospital, among the stands.
    beds: Vec<usize>,
    /// Who looks, and from where.
    eye: Vec3,
    /// For pictures: `FP_FIGHT=seconds[,who,who]` until these two, or two who are not at home,
    /// come to blows.
    provoked: Option<(f32, Option<[usize; 2]>)>,
    /// What each says now, and what there is to say.
    voices: Vec<Voice>,
    /// Per-walker zero-allocation streaming lip-sync consumers (`1:1` with `voices`).
    stream_voices: Vec<StreamingNpcVoice>,
    /// Active vocal effort per walker (e.g. `Shouting` for urgent pain/help cries).
    voice_efforts: Vec<VoiceEffort>,
    /// Computed streaming lip-sync muscle state per walker (`1:1` with `stream_voices`).
    stream_faces: Vec<FaceMuscleState>,
    /// Maps `IslandSoundscape` streaming mixer slot (`0..MAX_ACTIVE_VOICES`) to walker index.
    slot_walkers: [Option<usize>; MAX_ACTIVE_VOICES],
    /// Bounded causal scheduler pre-warming approaching meeting lines into `stream_cache`.
    prewarmer: VoicePrewarmer,
    /// Bounded in-memory LRU cache of encoded `FPVS1` voice streams (zero disk writes).
    stream_cache: VoiceStreamCache,
    /// Rate-limit cooldown so nearby witnesses don't spam overlapping help cries (s).
    witness_cry_cool: f32,
    pub lines: Lines,
    /// A voice for each of them, and which is whose.
    pub cast: Option<VoiceCast>,
    voice_of: Vec<Option<usize>>,
    /// Who talks to the player, and turns to them.
    tells: Option<usize>,
    /// Where the player is on foot.
    pub player: Option<Vec3>,
    /// What they make of the player.
    pub street: Street,
    /// `FP_SAY=who,line,from`: for films, said once that walker has a body, not before `from` (s).
    /// `any` is whoever is about.
    asked: Option<(Option<usize>, String, f64)>,
    told: usize,
    /// Sound is heard this long after the game has made it (s).
    pub sound_lag: f32,
}

/// A walker whom a car has hit: their body falls, and the crowd moves it again once it stands.
struct Down {
    who: usize,
    hero: Option<Box<Hero>>,
    rests: Option<Rests>,
    phys: Physique,
    vel: Vec3,
    time: f32,
    /// What a step has left over, seconds.
    rest: f32,
    /// They cannot get up, and somebody has to fetch them.
    stays: bool,
}

/// Two walkers in a fight, which moves them instead of the crowd.
struct Fight {
    who: [usize; 2],
    brawl: Brawl,
    /// The rest of their bodies, for afterwards.
    rests: [Option<Rests>; 2],
    /// Who still belongs to it, and whether the living town knows how it ended.
    in_it: [bool; 2],
    told: bool,
    last_landed: [u32; 2],
    last_down: [bool; 2],
}

impl std::fmt::Debug for Crowd {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Crowd").field("walkers", &self.walkers.len()).finish()
    }
}

fn wrap_pi(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

/// Where cars and boards go: places along the roads, and the skate spot.
pub(super) fn streets(lay: &Layout) -> Vec<(Vec3, f32)> {
    let spot = super::world::skate_spot(lay);
    let roads = lay.roads.iter().filter(|r| r.kind != RoadKind::Dirt).flat_map(|r| {
        r.pts.windows(2).flat_map(|w| {
            let n = (w[0].distance(w[1]) / 2.0).ceil().max(1.0) as usize;
            (0..n).map(move |k| w[0].lerp(w[1], k as f32 / n as f32))
        }).map(|p| (p, 0.5 * r.width + 0.5))
    });
    std::iter::once((spot.center, 9.0)).chain(roads).collect()
}

/// From this far away people come to dance, metres.
const DANCE_FROM: f32 = 60.0;
/// Seconds between the walk and a dyadic [`Duo`] greeting/conversation, softly.
const DUO_BLEND: f32 = 0.45;

/// Maps an Eris dyadic [`Social`] intent to the matching [`foreplay_motion::duo::Kind`].
pub fn social_duo_kind(social: Social) -> DuoKind {
    match social {
        Social::Wave => DuoKind::Wave,
        Social::Handshake => DuoKind::Handshake,
        Social::Hug => DuoKind::Hug,
        Social::HoldHands => DuoKind::HoldHands,
        Social::Talk => DuoKind::Talk,
        Social::Argue => DuoKind::Argue,
    }
}

/// Two walkers meeting face-to-face under Eris [`Deed::Meet`], driven by [`Duo`].
struct Meeting {
    who: [usize; 2],
    social: Social,
    mid: Vec3,
    yaw: f32,
    starts: [(Vec3, f32); 2],
    since: f32,
    begun: Option<MeetingBegun>,
    prewarm_key: Option<u64>,
}

struct MeetingBegun {
    duo: Option<Duo>,
    at: f64,
    now: Together,
}

impl Meeting {
    fn new(who: [usize; 2], social: Social, mid: Vec3, yaw: f32, builds: Option<[DuoBuild; 2]>) -> Self {
        let kind = social_duo_kind(social);
        let b = builds.unwrap_or_else(|| [DuoBuild::plain(1.75), DuoBuild::plain(1.75)]);
        let places = Duo::new(kind, b, 0).places();
        let rot = Quat::from_rotation_y(yaw);
        let starts = [0, 1].map(|k| (mid + rot * places[k].at.with_y(0.0), wrap_pi(yaw + places[k].yaw)));
        Self { who, social, mid, yaw, starts, since: 0.0, begun: None, prewarm_key: None }
    }

    fn frame(&self) -> Mat4 {
        Mat4::from_rotation_translation(Quat::from_rotation_y(self.yaw), self.mid)
    }

    fn place(&self, k: usize) -> (Vec3, f32) {
        self.starts[k]
    }

    fn active(&self) -> bool {
        self.begun.is_some()
    }

    fn begin(&mut self, builds: Option<[DuoBuild; 2]>, now: f64, seed: u32) {
        let kind = social_duo_kind(self.social);
        let mut duo = builds.map(|b| {
            let mut d = Duo::new(kind, b, seed);
            if matches!(kind, DuoKind::Talk | DuoKind::Argue | DuoKind::HoldHands) {
                d.stay(60.0);
            }
            d
        });
        let mut together = Together::default();
        if let Some(d) = &mut duo {
            d.at(0.0, &mut together);
        }
        self.begun = Some(MeetingBegun { duo, at: now, now: together });
    }

    fn step(&mut self, now: f64) -> [(Vec3, f32); 2] {
        let frame = self.frame();
        let Some(b) = &mut self.begun else { return self.starts };
        let Some(d) = &mut b.duo else { return self.starts };
        let t = (now - b.at) as f32;
        d.at(t, &mut b.now);
        [0, 1].map(|k| {
            let pos = frame.transform_point3(b.now.bodies[k].pos[0].with_y(0.0));
            let yaw = wrap_pi(self.yaw + foreplay_motion::skeleton::yaw_of(b.now.bodies[k].rot[0]));
            (pos, yaw)
        })
    }

    fn draws(&self, k: usize, partner: &mut Partner, body: &mut GamePerson, now: f64, clock: f32, walks: &Laid, near: bool) -> Vec<DynDraw> {
        let Some(b) = self.begun.as_ref().filter(|b| b.duo.is_some()) else {
            return body.wears(walks.clone(), clock, Mat4::IDENTITY);
        };
        if b.now.bodies[k].pos.is_empty() {
            return body.wears(walks.clone(), clock, Mat4::IDENTITY);
        }
        let spec = partner.pose(&b.now, k);
        if near {
            body.live(&FaceMuscles::default(), clock);
        }
        let (skull, turn) = partner.skull();
        let Some(mut laid) = body.lay(&spec, skull, turn) else { return Vec::new() };
        let t = (now - b.at) as f32;
        let share = (t / DUO_BLEND).clamp(0.0, 1.0);
        let frame = self.frame();
        if share < 1.0 {
            laid.come_from(&walks.moved(frame.inverse()), share * share * (3.0 - 2.0 * share));
        }
        if near {
            body.let_hair_fall(laid.turn);
        }
        body.flesh_out(&mut laid, frame, clock);
        body.wears(laid, clock, frame)
    }
}

/// The last steps to the very spot `goal`, then a turn to `yaw`. True once
/// they stand there.
fn come_to(w: &mut Walker, nav: &NavGraph, world: &dyn WorldQuery, goal: Vec2, yaw: f32, dt: f32) -> bool {
    let turn_to = |w: &mut Walker, yaw: f32, rate: f32| {
        let d = wrap_pi(yaw - w.yaw);
        w.yaw = wrap_pi(w.yaw + d.clamp(-rate * dt, rate * dt));
        wrap_pi(yaw - w.yaw).abs()
    };
    let here = Vec2::new(w.pos.x, w.pos.z);
    let off = goal - here;
    let far = off.length();
    if far > 0.03 {
        let own = if w.spares.is_some() { foreplay_motion::crutches::PACE } else { w.pace };
        let want = own.min(0.12 + 1.6 * far);
        w.speed += (want - w.speed) * (1.0 - (-6.0 * dt).exp());
        let p = here + off / far * (w.speed * dt).min(far);
        w.pos = Vec3::new(p.x, nav.stand_height(world, p), p.y);
        turn_to(w, if far > 0.35 { off.x.atan2(off.y) } else { yaw }, 4.0);
        return false;
    }
    w.speed = 0.0;
    turn_to(w, yaw, 3.0) < 0.02
}

/// The way on foot: between the walls of the hill town, or along the streets of the island.
fn way(lives: Option<&Lives>, nav: &NavGraph, from: Vec2, to: Vec2) -> Vec<Vec2> {
    lives.and_then(|l| l.paths.route(from, to)).unwrap_or_else(|| nav.route(from, to))
}

/// Whether the last steps from `here` to `goal` are all that is left.
fn close_by(lives: Option<&Lives>, here: Vec2, goal: Vec2) -> bool {
    here.distance(goal) < 4.0 && lives.is_none_or(|l| l.paths.clear(here, goal))
}

/// The way from `here` to `goal` round something at `mid` that is `r` wide: `goal` itself once
/// nothing is in between.
fn round(here: Vec2, goal: Vec2, mid: Vec2, r: f32) -> Vec2 {
    let (a, b) = (here - mid, goal - mid);
    let turn = a.angle_to(b);
    if turn.abs() < 0.35 || a.length() < b.length() + 0.05 {
        return goal;
    }
    let along = (goal - here).normalize_or_zero();
    let nearest = here + along * (mid - here).dot(along).clamp(0.0, here.distance(goal));
    if a.length() > r + 0.3 && nearest.distance(mid) > r {
        return goal;
    }
    mid + Vec2::from_angle(turn.clamp(-0.5, 0.5)).rotate(a.normalize()) * r
}

/// Whoever sits down stays until the living town has something else for them, seconds.
const STAYS: f32 = 1_500.0;

/// Someone who is not one of the named townsfolk, with a face from real scans.
pub(super) fn stranger(seed: u64) -> Option<Person> {
    Person::new(&PersonRecipe::random_scanned(seed)).ok()
}

impl Crowd {
    /// `with_bodies = false` simulates only (tests).
    pub fn new(lay: &Layout, world: &dyn WorldQuery, with_bodies: bool) -> Self {
        Self::with_routes(lay, world, with_bodies, (Arc::new(NavGraph::build(lay)), Arc::new(Places::new(lay))))
    }

    pub(super) fn with_routes(lay: &Layout, world: &dyn WorldQuery, with_bodies: bool, (nav, places): super::rpg::TownRoutes) -> Self {
        let defs = roster();
        let mut stands = Stands::in_town(&places, world, &streets(lay), &crate::town::plaza_furniture(lay));
        // Register the plaza's stone benches and café tables with parametric knacks and Eris pulls
        // so both the player (`E`) and autonomous passers-by can sit immediately in standard play.
        let seats = crate::town::plaza_seats(lay);
        for (at, yaw) in &seats.benches {
            stands.register_placed("bench", *at, *yaw, Some(Vec3::new(1.5, 0.50, 0.45)), 0.9, None);
        }
        for (at, chairs) in seats.cafes.iter().flatten() {
            let chairs = chairs.iter().map(|(p, yaw)| DuoPlace { at: *p - *at, yaw: *yaw }).collect();
            stands.register_knack_with_pulls(foreplay_motion::knacks::cafe_table(chairs), *at, 0.0, 0.9, None, |t| {
                // Three tables sit close together per café, so scale per-table pull so the cluster
                // shares the plaza naturally with benches, the fountain, the bar and the ashtray.
                for (_, w) in &mut t.gives {
                    *w *= 0.55;
                }
                t.costs = 0.35;
                t.reach = 28.0;
            });
        }
        let mut walkers = Vec::new();
        for i in 0..size() {
            let mut w = Walker { pos: Vec3::ZERO, yaw: 0.0, speed: 0.0, pace: 1.15 + (i % 4) as f32 * 0.12, route: Vec::new(), leg: 0, linger: 0.0, stuck: 0.0, tries: 0, rng: 0xa5a5_1234_0000_0001 ^ ((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)), roster: (i * 5 + 3) % defs.len(), who: 0, errand: None, game: None, body: Chooser::default(), lies: None, was_lying: false, fall_cool: 0.0, shock: None, aim: None, goal: None, inside: None, aches: Aches::default(), pale: 0.0, marks: Vec::new(), sling: None, spares: None, bed: None };
            let start = Self::destination(&places, &mut w);
            let p = start + Vec2::new(w.rand() - 0.5, w.rand() - 0.5) * 6.0;
            w.pos = Vec3::new(p.x, nav.stand_height(world, p), p.y);
            w.yaw = w.rand() * std::f32::consts::TAU;
            w.linger = w.rand() * 3.0;
            // Their real age comes with their body.
            w.who = stands.meet(w.pos, 30.0, w.rng);
            walkers.push(w);
        }
        let rx = with_bodies.then(|| {
            let (tx, rx) = mpsc::channel();
            let jobs: Vec<(usize, usize)> = walkers.iter().enumerate().map(|(i, w)| (i, w.roster)).collect();
            let models = super::asset_root().is_some();
            std::thread::Builder::new()
                .name("crowd-meshes".into())
                .spawn(move || {
                    let defs = roster();
                    let mut cache: Vec<(&str, Arc<super::models::CharacterAsset>)> = Vec::new();
                    for (i, r) in jobs {
                        let def = &defs[r];
                        let file = FILES[i % FILES.len()];
                        let asset = models
                            .then(|| {
                                if let Some((_, a)) = cache.iter().find(|(f, _)| *f == file) {
                                    return Some(a.clone());
                                }
                                let a = super::models::npc_asset(file)?;
                                cache.push((file, a.clone()));
                                Some(a)
                            })
                            .flatten();
                        let mut h = match asset {
                            Some(a) => Hero::from_model(a, def.preset.prop, def.gait, def.preset.prop.height),
                            None => Hero::from_character(Arc::new(Hero::build(&def.preset, Detail::Npc)), def.gait),
                        };
                        h.set_board_tier(0);
                        h.set_idle_clip(None);
                        if tx.send((i, h)).is_err() {
                            break;
                        }
                    }
                })
                .ok();
            rx
        });
        let n = walkers.len();
        let asked = std::env::var("FP_SAY").ok().and_then(|v| {
            let mut v = v.split(',');
            let who = v.next().filter(|w| *w != "any").map(str::parse).transpose().ok()?;
            Some((who, v.next()?.to_string(), v.next().map_or(Ok(0.0), str::parse).ok()?))
        });
        Self { aside: false, walkers, people: Vec::new(), people_rx: None, waits: Arc::new(()), heroes: (0..n).map(|_| None).collect(), lods: (0..n).map(|_| None).collect(), rx, nav, places, frame: 0, stands, hour: 12.0, couple: None, rests: 0.0, meetings: Vec::new(), lives: None, fights: Vec::new(), downs: Vec::new(), moves: None, beds: Vec::new(), eye: Vec3::INFINITY, provoked: None, voices: (0..n).map(|_| Voice::default()).collect(), stream_voices: vec![StreamingNpcVoice::new(); n], voice_efforts: vec![VoiceEffort::Conversational; n], stream_faces: vec![FaceMuscleState::neutral(); n], slot_walkers: [None; MAX_ACTIVE_VOICES], prewarmer: VoicePrewarmer::default(), stream_cache: VoiceStreamCache::new(PREWARM_CACHE_ENTRIES), witness_cry_cool: 0.0, lines: Lines::from_env(), cast: VoiceCast::from_env(), voice_of: vec![None; n], tells: None, player: None, street: Street::default(), asked, told: 0, sound_lag: 0.0 }
    }

    /// Has walker `i` say something with an explicit vocal effort; `false` if they were to say it
    /// only when quiet, and aren't.
    pub fn say_with_effort(&mut self, i: usize, what: Utterance<Heard>, when: When, effort: VoiceEffort) -> bool {
        let clock = self.stands.clock;
        if self.voices.get_mut(i).is_some_and(|v| v.say(what, when, clock)) {
            if let Some(slot) = self.voice_efforts.get_mut(i) {
                *slot = effort;
            }
            return true;
        }
        false
    }

    /// Has walker `i` say something; `false` if they were to say it only when quiet, and aren't.
    pub fn say(&mut self, i: usize, what: Utterance<Heard>, when: When) -> bool {
        self.say_with_effort(i, what, when, VoiceEffort::Conversational)
    }

    /// Plays a recorded `Hurt` line or zero-asset synthesized pain cry on walker `i`.
    fn cry_pain(&mut self, i: usize, severe: bool) {
        let Some(seed) = self.walkers.get(i).map(|w| w.rng) else { return };
        let cry = self
            .lines
            .for_intent(SpeechIntent::Hurt, self.told, seed)
            .unwrap_or_else(|| pain_cry(seed, severe));
        if self.say_with_effort(i, cry, When::Now, VoiceEffort::Shouting) {
            self.told += 1;
        }
    }

    /// Plays a recorded `Help` line or zero-asset synthesized help cry on witness `i`.
    fn cry_help(&mut self, i: usize) {
        let Some(seed) = self.walkers.get(i).map(|w| w.rng) else { return };
        let cry = self
            .lines
            .for_intent(SpeechIntent::Help, self.told, seed)
            .unwrap_or_else(|| help_cry(seed));
        if self.say_with_effort(i, cry, When::IfQuiet, VoiceEffort::Shouting) {
            self.told += 1;
        }
    }

    /// Who the player at `at` could talk to: a passer-by at arm's length who isn't dancing
    /// or in a game, if there is anything to say. Who sits or eats says it from there.
    pub fn talker(&self, at: Vec3) -> Option<usize> {
        let free = |i: &usize| {
            let w = &self.walkers[*i];
            w.inside.is_none()
                && w.lies.is_none()
                && w.game.is_none()
                && !self.fighting(*i)
                && !self.is_down(*i)
                && !self.voices[*i].talks()
                && !self.couple.as_ref().is_some_and(|c| c.who.contains(i))
                && !self.meetings.iter().any(|m| m.active() && m.who.contains(i))
        };
        let far = |i: &usize| self.walkers[*i].pos.distance(at);
        (0..self.walkers.len()).filter(|i| !self.lines.is_empty() && far(i) < 1.8 && free(i)).min_by(|a, b| far(a).total_cmp(&far(b)))
    }

    /// Walker `i` says their next line to the player.
    pub fn greets(&mut self, i: usize) {
        if let Some(l) = self.lines.nth(self.told, self.walkers[i].rng) && self.say(i, l, When::IfQuiet) {
            self.told += 1;
            self.tells = Some(i);
        }
    }

    fn set_individual_voices(&self, mix: &mut IslandSoundscape) {
        for (i, (w, v)) in self.walkers.iter().zip(&self.voices).enumerate() {
            if let Some((line, t)) = v.sound(self.stands.clock).filter(|_| w.inside.is_none()) {
                let effort = match v.delivery() {
                    Some(Delivery::Sung) => VoiceEffort::Sung,
                    _ => self.voice_efforts.get(i).copied().unwrap_or(VoiceEffort::Conversational),
                };
                mix.set_voice_with_effort(i as u32, line, w.pos + Vec3::Y * MOUTH, t, effort);
            }
        }
    }

    /// Binds an `IslandSoundscape` streaming voice `slot` (`0..MAX_ACTIVE_VOICES`)
    /// to `walker_idx`, clearing any prior slot mapped to that same walker.
    pub fn bind_stream_slot(&mut self, slot: usize, walker_idx: usize) {
        if slot >= MAX_ACTIVE_VOICES || walker_idx >= self.walkers.len() {
            return;
        }
        for entry in &mut self.slot_walkers {
            if *entry == Some(walker_idx) {
                *entry = None;
            }
        }
        self.slot_walkers[slot] = Some(walker_idx);
    }

    /// Unbinds an `IslandSoundscape` streaming voice `slot`, resetting that
    /// walker's cached streaming face state to neutral.
    pub fn unbind_stream_slot(&mut self, slot: usize) {
        let Some(entry) = self.slot_walkers.get_mut(slot) else { return };
        if let Some(walker_idx) = entry.take()
            && let Some(face) = self.stream_faces.get_mut(walker_idx)
        {
            *face = FaceMuscleState::neutral();
        }
    }

    /// Pulls sample-locked visemes from bound `IslandSoundscape` streaming voice
    /// slots into per-walker [`StreamingNpcVoice`] consumers, steps them in
    /// zero-allocation chunks, and persists each [`FaceMuscleState`]. Returns
    /// the active talking count.
    pub fn sync_streaming_faces(&mut self, mix: &mut IslandSoundscape, dt: f32) -> usize {
        let clock = self.stands.clock;
        for slot in 0..MAX_ACTIVE_VOICES {
            if let Some((ep, v)) = mix.take_stream_viseme(slot)
                && let Some(walker_idx) = self.slot_walkers[slot]
                && let Some(sv) = self.stream_voices.get_mut(walker_idx)
            {
                sv.push_viseme(ep, v.phoneme_id, v.amp, clock);
            }
        }
        let mut buf = [FaceMuscleState::neutral(); MAX_ACTIVE_VOICES];
        let len = self.stream_voices.len().min(self.stream_faces.len());
        let mut active = 0usize;
        let mut offset = 0usize;
        while offset < len {
            let end = (offset + MAX_ACTIVE_VOICES).min(len);
            let chunk = end - offset;
            active += StreamingNpcVoice::step_batch(
                &mut self.stream_voices[offset..end],
                dt,
                &mut buf[..chunk],
            );
            self.stream_faces[offset..end].copy_from_slice(&buf[..chunk]);
            offset = end;
        }
        active
    }

    /// Read-only access to walker `i`'s [`StreamingNpcVoice`] consumer.
    #[must_use]
    pub fn stream_voice(&self, i: usize) -> Option<&StreamingNpcVoice> {
        self.stream_voices.get(i)
    }

    /// Read-only access to walker `walker_idx`'s persisted streaming [`FaceMuscleState`].
    #[must_use]
    pub fn stream_face(&self, walker_idx: usize) -> Option<&FaceMuscleState> {
        self.stream_faces.get(walker_idx)
    }

    /// Summarizes outdoor walkers' moods into a compact [`CrowdMoodHistogram`]
    /// attenuated against `eye`, suitable for [`IslandSoundscape::set_crowd_murmur`].
    #[must_use]
    pub fn crowd_mood_histogram(&self, eye: Vec3) -> CrowdMoodHistogram {
        let mut sample = CrowdMoodSample::default();
        let mut centroid = Vec3::ZERO;
        for w in self.walkers.iter().filter(|w| w.inside.is_none()) {
            let m = self.stands.mood(w.who);
            sample.accumulate(m.happy, m.sad, m.angry, m.afraid, m.surprised, m.pain);
            centroid += w.pos;
        }
        let finalized = sample.finalize();
        if finalized.total_people == 0 {
            return CrowdMoodHistogram::CALM_EMPTY;
        }
        centroid /= finalized.total_people as f32;
        let distance_m = if eye.is_finite() { centroid.distance(eye) } else { 2_000.0 };
        let density = (finalized.total_people as f32 / 32.0).clamp(0.0, 1.0);
        CrowdMoodHistogram {
            total_people: finalized.total_people,
            happy: finalized.happy,
            angry: finalized.angry,
            panic: finalized.panic,
            mourn: finalized.mourn,
            density,
            distance_m,
        }
    }

    /// Lets it be heard what they say: at the time that also moves their faces.
    pub fn sounds(&self, mix: &mut IslandSoundscape) {
        self.sounds_at(mix, self.eye);
    }

    /// Like [`Self::sounds`], attenuating the unified [`foreplay_audio::CrowdMurmurBed`]
    /// relative to an explicit camera `eye`.
    pub fn sounds_at(&self, mix: &mut IslandSoundscape, eye: Vec3) {
        self.set_individual_voices(mix);
        let hist = if eye.is_finite() {
            self.crowd_mood_histogram(eye)
        } else {
            CrowdMoodHistogram::CALM_EMPTY
        };
        mix.set_crowd_murmur(hist);
    }

    /// Outdoor ambient noise floor (dB SPL) scaled cleanly by crowd size.
    fn crowd_ambient_db(&self) -> f32 {
        let outdoor = self.walkers.iter().filter(|w| w.inside.is_none()).count() as f32;
        let load = (outdoor / 32.0).clamp(0.0, 1.5);
        DEFAULT_AMBIENT_DB + 20.0 * load
    }

    /// Feeds audible rendered [`foreplay_audio::AcousticPulse`] emissions from `mix`
    /// back into Eris inverse-square acoustic perception, turning alerted idle
    /// walkers slightly toward the sound source. Returns total hearing events.
    pub fn react_to_acoustic_pulses(&mut self, mix: &IslandSoundscape, world: &dyn WorldQuery) -> usize {
        let pulses = mix.acoustic_pulses();
        if pulses.is_empty() {
            return 0;
        }
        let ambient_db = self.crowd_ambient_db();
        let ground = QueryGround { world, time: self.stands.clock as f32 };
        let mut total = 0usize;
        for pulse in pulses {
            let source_who = match pulse.source_kind {
                PULSE_SOURCE_RECORDED => self.walkers.get(pulse.slot as usize).map(|w| w.who),
                PULSE_SOURCE_STREAMING => self
                    .slot_walkers
                    .get(pulse.slot as usize)
                    .and_then(|&idx| idx)
                    .and_then(|idx| self.walkers.get(idx))
                    .map(|w| w.who),
                _ => None,
            };
            let pos = Vec3::from_array(pulse.pos);
            let heard = self.stands.cast.hear_acoustic(source_who, pos, pulse.db_spl, ambient_db, &ground);
            total += heard.len();
            for ev in heard {
                if ev.audibility < ALERT_AUDIBILITY_THRESHOLD {
                    continue;
                }
                let Some(j) = self.walkers.iter().position(|w| w.who == ev.listener) else { continue };
                if self.fighting(j) || self.is_down(j) || self.meetings.iter().any(|m| m.active() && m.who.contains(&j)) || self.couple.as_ref().is_some_and(|c| c.who.contains(&j)) {
                    continue;
                }
                let w = &mut self.walkers[j];
                if w.aim == Some(Aim::Taken) || w.inside.is_some() || w.sits() || w.game.is_some() || w.lies.is_some() {
                    continue;
                }
                let to = pos - w.pos;
                if to.x * to.x + to.z * to.z > 1e-4 {
                    let want = to.x.atan2(to.z);
                    w.yaw = wrap_pi(w.yaw + wrap_pi(want - w.yaw).clamp(-0.6, 0.6));
                }
            }
        }
        total
    }

    /// Watches approaching [`Deed::Meet`] pairs, schedules mood-matched greeting
    /// cues on [`VoicePrewarmer`], and warms up to 2 pending lines per tick into
    /// the bounded in-memory `FPVS1` [`VoiceStreamCache`]. Returns newly warmed count.
    pub fn prewarm_approaching_meetings(&mut self) -> usize {
        for m in &mut self.meetings {
            if m.active() || m.prewarm_key.is_some() {
                continue;
            }
            let speaker_idx = m.who[0];
            let Some(w) = self.walkers.get(speaker_idx) else { continue };
            let mood = self.stands.mood(w.who);
            let cue = VoiceCue::from_mood(mood.happy, mood.sad, mood.angry, mood.afraid, mood.surprised, mood.pain);
            let (text, _) = cue_phrase_and_timeline(cue, w.rng);
            let effort = cue_voice_effort(cue);
            let sung = cue.is_sung();
            let speaker_id = w.who as u64;
            let key = voice_cache_key(speaker_id, text, effort, sung);
            let eta_s = (w.pos.distance(m.place(0).0) / w.pace.max(0.5)).max(0.0);
            if self.prewarmer.schedule_approach(key, speaker_id, text, effort, sung, PREWARM_SAMPLE_RATE, eta_s)
                || self.prewarmer.has_warmed(&mut self.stream_cache, key)
            {
                m.prewarm_key = Some(key);
            }
        }
        self.prewarmer.warm_into_cache(&mut self.stream_cache, MAX_PREWARM_PER_TICK, |job| {
            let wps = if job.sung { 2.0 } else { 3.1 };
            let visemes = text_to_viseme_timeline(&job.text, wps);
            let spans: Vec<(u8, f32)> = visemes
                .iter()
                .map(|v| (v.phoneme_id, (v.end_s - v.start_s).max(0.02)))
                .collect();
            let streamer = LiveContourStreamer::new(job.speaker_id, job.effort, job.sung)
                .with_sample_rate(job.sample_rate);
            let mut bytes = Vec::new();
            let _ = streamer.encode_to_wire(&spans, VoiceWireCodec::Pcm16, 1, &mut bytes);
            bytes
        })
    }

    /// Cancels any pending pre-warm job associated with `speaker_idx`'s meeting.
    pub fn cancel_meeting_prewarm(&mut self, speaker_idx: usize) {
        for m in &mut self.meetings {
            if m.who.contains(&speaker_idx)
                && let Some(key) = m.prewarm_key.take()
            {
                self.prewarmer.cancel_approach(key);
            }
        }
    }

    /// Retrieves a pre-warmed `FPVS1` PCM16 stream for `speaker_idx`'s meeting
    /// directly from [`VoiceStreamCache`] (`0` cold synthesis on arrival).
    pub fn take_prewarmed_line(&mut self, speaker_idx: usize) -> Option<Arc<[u8]>> {
        let key = self
            .meetings
            .iter()
            .find(|m| m.who.contains(&speaker_idx))
            .and_then(|m| m.prewarm_key)?;
        self.stream_cache.get(key)
    }

    /// From now on the walkers are people of the hill town, with homes, jobs and friends. It is
    /// [`Self::hour`] there.
    pub fn live_here(&mut self, lay: &Layout, world: &dyn WorldQuery) {
        let Some(mut lives) = Lives::new(lay, &self.nav, world, &mut self.stands, self.walkers.len(), self.hour) else { return };
        for i in 0..self.walkers.len() {
            lives.is_called(i, TOWN.get(i).copied(), None);
            self.goes_in(i, &lives, world);
        }
        if let Some(c) = &lay.clinic {
            for b in c.spots().beds {
                let at = c.point(b.at);
                let knack = foreplay_motion::knacks::bed(b.at.y as f32);
                // The head lies the way the bed looks, the feet the other way.
                let yaw = c.yaw + b.yaw as f32 + std::f32::consts::PI;
                self.beds.push(self.stands.there_is(knack, at.with_y(c.at.y), yaw, 0.0));
            }
        }
        self.lives = Some(lives);
        self.provoked = std::env::var("FP_FIGHT").ok().and_then(|s| {
            let n: Vec<f32> = s.split(',').filter_map(|n| n.parse().ok()).collect();
            let two = n.get(1).zip(n.get(2)).map(|(a, b)| [*a as usize, *b as usize]);
            Some((*n.first()?, two.filter(|t| t.iter().all(|i| *i < size()))))
        });
    }

    /// Walker `i` is behind the door where they are now; who is out already comes out of it first.
    fn goes_in(&mut self, i: usize, lives: &Lives, world: &dyn WorldQuery) {
        let (_, place, mode) = lives.doing(i);
        let door = lives.door(lives.at(i));
        let w = &mut self.walkers[i];
        w.pos = Vec3::new(door.at.x, self.nav.stand_height(world, door.at), door.at.y);
        w.yaw = wrap_pi(door.yaw + std::f32::consts::PI);
        w.route.clear();
        w.linger = 0.0;
        w.inside = Some(if mode.is_some() { lives.at(i) } else { place });
    }

    /// The clock has jumped ahead: whatever they were at is over.
    fn later(&mut self, world: &dyn WorldQuery) {
        let Some(mut lives) = self.lives.take() else { return };
        for mut m in self.meetings.drain(..) {
            if let Some(key) = m.prewarm_key.take() {
                self.prewarmer.cancel_approach(key);
            }
            self.stands.cast.end_meeting(self.walkers[m.who[0]].who);
        }
        for mut f in std::mem::take(&mut self.fights) {
            for k in 0..2 {
                if f.in_it[k] && let Some(slot) = self.people.get_mut(f.who[k]) {
                    *slot = f.gives_back(k);
                }
            }
        }
        for d in std::mem::take(&mut self.street.duels) {
            let i = d.who;
            if let Some(slot) = self.people.get_mut(i) {
                *slot = d.gives_back();
            }
        }
        for d in std::mem::take(&mut self.downs) {
            let i = d.who;
            if let Some(slot) = self.people.get_mut(i) {
                *slot = d.gives_back();
            }
        }
        for i in 0..self.walkers.len() {
            lives.lets_go(i, &mut self.stands);
            let w = &mut self.walkers[i];
            if let Some((spot, _)) = w.bed.take() {
                self.stands.free(&spot, w.who);
            }
            if let Some(e) = w.errand.take() {
                self.stands.free(&e.spot, w.who);
            }
            if w.game.is_some_and(|g| g.at_it.is_some())
                && let Some(court) = &mut self.stands.court
            {
                court.busy = false;
            }
            (w.game, w.goal, w.aim, w.lies, w.was_lying, w.fall_cool, w.shock, w.body, w.speed) = (None, None, None, None, false, 0.0, None, Chooser::default(), 0.0);
            self.goes_in(i, &lives, world);
        }
        self.lives = Some(lives);
    }

    /// Dress the passers-by as Persona people (`foreplay-people`: real
    /// scan-based bodies on Genny's skeleton) instead of the imported
    /// townsfolk models. Bodies build on a worker thread (~0.1 s each), and then
    /// their clothes.
    pub fn use_persona_people(&mut self, seed: u64) {
        // Direct callers can switch after creating an ordinary crowd. Drop
        // the old queue so FP_WAIT_MODELS cannot wait on hidden characters
        // and no cached GLB or SDF pose can outlive its actor.
        if self.rx.take().is_some() {
            self.heroes.iter_mut().for_each(|h| *h = None);
            self.lods.iter_mut().for_each(|l| *l = None);
        }
        let n = self.walkers.len();
        self.people = (0..n).map(|_| None).collect();
        if let Some(b) = &mut self.stands.band {
            b.hire(!cfg!(test));
        }
        let (tx, rx) = mpsc::channel();
        let waits = Arc::downgrade(&self.waits);
        std::thread::Builder::new()
            .name("crowd-people".into())
            .spawn(move || {
                let mut undressed = Vec::new();
                // A few ways of walking, shared between people.
                let styles = [Style::default(), Style::confident(), Style::relaxed()].map(|s| super::people::shared_motion(&s));
                tx.send((0, Comes::Moves(styles[1].database()))).ok();
                for i in 0..n {
                    let body = match TOWN.get(i) {
                        Some(name) => GamePerson::named_in(name, FAR_HAIR, |o| wardrobe::painted(name, o)),
                        None => stranger(seed.wrapping_mul(1_000_003).wrapping_add(i as u64)).and_then(|p| GamePerson::new(p, FAR_HAIR)),
                    };
                    let Some(body) = body else { continue };
                    let Some(mover) = Mover::new(&styles[i % styles.len()], &body.person, [0.0; 3], 0.0) else { continue };
                    let hands = Hands::new(&body, i as u32 + 5);
                    let ball = Baller::new(&body.person, &styles[i % styles.len()], i as u32 + 5);
                    let partner = Partner::new(&body.person);
                    undressed.extend(TOWN.get(i).map(|name| (i, *name, name.to_string(), body.fitting())));
                    if tx.send((i, Comes::Body(Box::new(PersonBody::new(body, mover, hands, ball, partner))))).is_err() {
                        return;
                    }
                }
                // Tests have better things to do.
                if cfg!(test) {
                    return;
                }
                let wanted = || waits.strong_count() > 0;
                wardrobe::keep_dressed_with(
                    &undressed, &wanted,
                    |i, c| tx.send((i, Comes::Clothes(Box::new(c)))).is_ok(),
                    || {
                        for (i, _, _, of) in &undressed {
                            if !wanted() { return false; }
                            if let Some(hair) = of.tresses(HAIR) && tx.send((*i, Comes::Hair(Box::new(hair)))).is_err() {
                                return false;
                            }
                        }
                        true
                    },
                );
            })
            .ok();
        self.people_rx = Some(rx);
    }

    /// True once [`Self::use_persona_people`] was called.
    pub fn persona_people(&self) -> bool {
        self.people_rx.is_some()
    }

    fn destination(places: &Places, w: &mut Walker) -> Vec2 {
        let r = w.rand();
        let place = match (r * 8.0) as u32 {
            0 | 1 => Place::Plaza(w.rand() * std::f32::consts::TAU, 0.4 + w.rand() * 0.5),
            2 => Place::HarbourPlaza,
            3 | 4 => Place::Boardwalk(w.rand()),
            5 => Place::Beach((w.rand() - 0.5) * 60.0),
            6 => Place::Bakery,
            _ => Place::Church,
        };
        let (p, _) = places.resolve(place);
        p + Vec2::new(w.rand() - 0.5, w.rand() - 0.5) * 3.0
    }

    /// Feet positions (traffic brakes for them).
    pub fn positions(&self) -> Vec<Vec3> {
        self.walkers.iter().filter(|w| w.inside.is_none()).map(|w| w.pos).collect()
    }

    /// Who of the living town stands in the middle of the view, up to 7 metres away: their name and
    /// age, what they do now, and everything that is wrong with them, the worst first.
    pub fn read(&self, eye: Vec3, look: Vec3) -> Option<(String, String, Vec<String>)> {
        let lives = self.lives.as_ref()?;
        let off = |i: usize| {
            let w = &self.walkers[i];
            let at = w.bed.map_or(w.pos + Vec3::Y * 1.2, |(s, _)| s.at + Vec3::Y * 0.3);
            let to = at - eye;
            (w.bed.is_some() || w.inside.is_none()).then(|| (to.length(), to.angle_between(look))).filter(|(far, _)| (0.3..7.0).contains(far))
        };
        let (i, _) = (0..self.walkers.len().min(lives.who.len())).filter_map(|i| Some((i, off(i)?.1))).filter(|n| n.1 < 0.22).min_by(|a, b| a.1.total_cmp(&b.1))?;
        let id = lives.who[i];
        let town = &lives.world;
        Some((format!("{}, {}", town.name(id), town.who(id).age), town.thinking(id), town.ails(id)))
    }

    /// Place and facing of walker number `who`, or of the first who uses the thing of that name.
    pub fn whereabouts(&self, who: &str) -> Option<(Vec3, f32)> {
        if who == "bed" {
            let (spot, _) = self.walkers.iter().find_map(|w| w.bed)?;
            return Some((spot.at, spot.yaw));
        }
        if who == "fight" {
            // From beside them.
            let f = self.fights.first()?;
            let [a, b] = f.who.map(|i| self.walkers[i].pos);
            let to = b - a;
            return Some((a.lerp(b, 0.5), to.z.atan2(-to.x)));
        }
        let w = &self.walkers[self.answers(who).next()?];
        Some(w.errand.filter(|e| e.at_it.is_some()).map_or((w.pos, w.yaw), |e| (e.spot.at, e.spot.yaw)))
    }

    /// The walkers that `who` can mean, in the words of [`Self::whereabouts`], and who are out.
    pub fn answers(&self, who: &str) -> impl Iterator<Item = usize> {
        let number = who.parse::<usize>().ok();
        (0..self.walkers.len()).filter(move |&i| {
            let w = &self.walkers[i];
            // (not whose clothes still hang on the worker: there is nobody to see yet)
            w.inside.is_none()
                && (number.is_some() || self.people.get(i).is_none_or(Option::is_some) || self.downs.iter().any(|d| d.who == i) || self.fighting(i))
                && match who {
                    _ if number.is_some() => number == Some(i),
                    "talking" => self.voices[i].talks(),
                    "sling" => w.sling.is_some(),
                    "crutches" => w.spares.is_some(),
                    "anybody" => true,
                    _ => w.errand.is_some_and(|e| e.at_it.is_some() && self.stands.stands[e.spot.stand].knack.id == who),
                }
        })
    }

    /// How fast walker `i` walks, metres a second; 0 for whoever is at something.
    pub fn pace(&self, i: usize) -> f32 {
        self.walkers.get(i).filter(|w| w.errand.is_none_or(|e| e.at_it.is_none())).map_or(0.0, |w| w.speed)
    }

    /// One fixed step. `avoid` = the player and cars (position, radius).
    pub fn step(&mut self, dt: f32, world: &dyn WorldQuery, avoid: &[(Vec3, f32)]) {
        let n = self.walkers.len();
        let snapshot: Vec<Vec3> = self.walkers.iter().map(|w| w.pos).collect();
        let hidden: Vec<bool> = self.walkers.iter().map(|w| w.inside.is_some()).collect();
        for w in &self.walkers {
            self.stands.cast.get_mut(w.who).at = w.pos;
        }
        self.witness_cry_cool = (self.witness_cry_cool - dt).max(0.0);
        for i in 0..n {
            self.walkers[i].fall_cool = (self.walkers[i].fall_cool - dt).max(0.0);
            self.sync_fall(i);
        }
        self.lives_on(dt, world, avoid);
        self.fights_on(dt, world, avoid);
        self.downs_on(dt, world);
        self.street_on(dt, world);
        self.stands.step(dt, self.hour);
        let now = self.stands.clock as f32;
        for (i, v) in self.voices.iter_mut().enumerate() {
            v.step(self.stands.clock);
            if !v.talks() && let Some(slot) = self.voice_efforts.get_mut(i) {
                *slot = VoiceEffort::Conversational;
            }
        }
        for w in &mut self.walkers {
            if w.shock.is_some_and(|s| now >= s.until) {
                w.shock = None;
                if self.lives.is_none() {
                    self.stands.days.remove(&w.who);
                }
            } else if w.shock.is_some() {
                let shock_feels = w.shock_feels(now);
                if self.lives.is_none() {
                    self.stands.days.insert(w.who, shock_feels);
                } else if let Some(day) = self.stands.days.get_mut(&w.who) {
                    *day = day.over(shock_feels.all());
                }
            }
        }
        let here = |i: &usize| self.people.get(*i).is_some_and(Option::is_some);
        let about = (0..n).filter(here).find(|i| self.walkers[*i].inside.is_none());
        if let Some(i) = self.asked.as_ref().filter(|(.., from)| self.stands.clock >= *from).and_then(|(i, ..)| i.filter(here).or(about.filter(|_| i.is_none())))
            && let Some((_, name, _)) = self.asked.take()
            && let Some(l) = self.lines.named(&name, self.walkers[i].rng)
        {
            self.say(i, l, When::Now);
        }
        if let Some(c) = &mut self.stands.court {
            c.step(dt, world);
        }
        self.pair_up(dt);
        self.meetings_on(world);
        if self.lives.is_some() || !self.meetings.is_empty() {
            self.prewarm_approaching_meetings();
        }
        for i in 0..n {
            if self.walkers[i].inside.is_some() || self.fighting(i) || self.is_down(i) {
                continue;
            }
            // Whoever is fetched waits where they are until nobody looks.
            if self.walkers[i].aim == Some(Aim::Taken) {
                self.walkers[i].speed = 0.0;
                continue;
            }
            // Who fell stays there until they are up again.
            if let Some((at, yaw)) = self.walkers[i].lies {
                let w = &mut self.walkers[i];
                let at = Vec2::new(at.x, at.z);
                w.pos = Vec3::new(at.x, self.nav.stand_height(world, at), at.y);
                (w.yaw, w.speed) = (yaw, 0.0);
                continue;
            }
            let in_meeting = self.meetings.iter().any(|m| m.who.contains(&i));
            // Who witnessed a nearby violent incident stops briefly and turns toward it.
            if let Some(shock) = self.walkers[i].shock {
                let w = &mut self.walkers[i];
                let busy = w.sits() || w.game.is_some() || self.couple.as_ref().is_some_and(|c| c.who.contains(&i)) || in_meeting;
                if !busy && !matches!(w.aim, Some(Aim::Fights(..))) {
                    w.speed = 0.0;
                    let to = shock.at - w.pos;
                    if to.x * to.x + to.z * to.z > 1e-4 {
                        w.yaw = wrap_pi(w.yaw + wrap_pi(to.x.atan2(to.z) - w.yaw).clamp(-8.0 * dt, 8.0 * dt));
                    }
                    continue;
                }
            }
            if self.holds(i, dt) {
                continue;
            }
            // Who talks on their way stands still for it, and turns to the player if they
            // are the one they talk to.
            let w = &mut self.walkers[i];
            if self.voices[i].talks() && self.street.haste(i).is_none() && !w.sits() && w.game.is_none() && !self.couple.as_ref().is_some_and(|c| c.who.contains(&i)) && !in_meeting {
                w.speed = 0.0;
                if let Some(at) = self.player.filter(|_| self.tells == Some(i)) {
                    let to = at - w.pos;
                    w.yaw = wrap_pi(w.yaw + wrap_pi(to.x.atan2(to.z) - w.yaw).clamp(-3.0 * dt, 3.0 * dt));
                }
                continue;
            }
            // Who has said yes to a dance or a dyadic meeting goes nowhere else.
            let flees = self.flees(i) || self.chases(i);
            let promised = self.couple.as_ref().is_some_and(|c| c.who.contains(&i)) || self.meeting_of(i).is_some();
            if !flees && (self.dances(i, dt, world) || self.meets(i, dt, world) || !promised && (self.plays(i, dt, world) || self.errand(i, dt, world))) {
                self.walkers[i].goal = None;
                continue;
            }
            if !flees && self.goes_home(i, dt, world) {
                continue;
            }
            let places = &self.places;
            let nav = &self.nav;
            let w = &mut self.walkers[i];
            if w.linger > 0.0 {
                w.linger -= dt;
                w.speed = 0.0;
                if w.linger <= 0.0 {
                    let to = match &self.lives {
                        Some(l) => l.about(w.rand(), w.rand()),
                        None => Self::destination(places, w),
                    };
                    w.route = way(self.lives.as_ref(), nav, Vec2::new(w.pos.x, w.pos.z), to);
                    w.leg = 1;
                }
                continue;
            }
            let Some(&goal) = w.route.get(w.leg) else {
                w.linger = 2.0 + w.rand() * 6.0;
                continue;
            };
            let here = Vec2::new(w.pos.x, w.pos.z);
            let to = goal - here;
            if to.length() < if self.lives.is_some() { 0.25 } else { 0.8 } {
                w.leg += 1;
                if w.leg > 3 {
                    w.tries = 0;
                }
                continue;
            }
            if w.stuck > 0.0 {
                w.stuck -= dt;
                w.speed = 0.0;
                continue;
            }
            let mut dir = to.normalize();
            // keep apart from the others, the player and cars
            let mut push = Vec2::ZERO;
            for (j, q) in snapshot.iter().enumerate() {
                if j != i && !hidden[j] {
                    let d = here - Vec2::new(q.x, q.z);
                    let l = d.length();
                    if l < 1.2 && l > 1e-3 {
                        push += d / l * (1.2 - l);
                    }
                }
            }
            // The post of the basket.
            if let Some(c) = &self.stands.court {
                let d = here - Vec2::new(c.at.x, c.at.z) + Vec2::new(c.hoop.out.x, c.hoop.out.z) * 1.4;
                let l = d.length();
                if l < 1.4 && l > 1e-3 {
                    push += d / l * (1.4 - l);
                }
            }
            // Not through the band; who wanted to go there goes elsewhere.
            if let Some(b) = &self.stands.band {
                let to = Vec2::new(b.at.x, b.at.z);
                let d = here - to;
                let l = d.length();
                if goal.distance(to) < band::WIDE && l < band::WIDE + 1.5 {
                    w.leg += 1;
                    continue;
                }
                if l < band::WIDE + 0.6 && l > 1e-3 {
                    push += d / l * (band::WIDE + 0.6 - l);
                }
            }
            // Ways through the hill town go round these already.
            let roomy = if self.lives.is_some() { 0.1 } else { 0.6 };
            for s in self.stands.stands.iter().filter(|s| s.wide > 0.0) {
                let d = here - Vec2::new(s.at.x, s.at.z);
                let l = d.length();
                if l < s.wide + roomy && l > 1e-3 && w.errand.is_none_or(|e| self.stands.stands[e.spot.stand].thing != s.thing) {
                    push += d / l * (s.wide + roomy - l);
                }
            }
            let mut blocked_ahead = false;
            for (p, r) in avoid {
                let d = here - Vec2::new(p.x, p.z);
                let l = d.length();
                if l < r + 1.0 && l > 1e-3 {
                    push += d / l * (r + 1.0 - l);
                }
                // a car right in front: wait
                if *r > 1.5 && (-d).dot(dir) > 0.0 && l < r + 2.5 {
                    blocked_ahead = true;
                }
            }
            let footing = if let Some(l) = self.lives.as_mut().filter(|l| i < l.steps.len()) {
                l.steps[i].pace(world, &l.world, &mut l.footing, l.who[i], w.pos, dir, now)
            } else { 1.0 };
            let target_speed = if blocked_ahead {
                0.0
            } else if w.spares.is_some() {
                foreplay_motion::crutches::PACE * footing
            } else {
                self.street.haste(i).unwrap_or_else(|| w.pace * Bearing::of(&self.stands.mood(w.who).all()).pace) * w.aches.pace() * footing
            };
            w.speed += (target_speed - w.speed) * (1.0 - (-4.0 * dt).exp());
            // Who stands in a doorway can leave it.
            let leaves = self.lives.is_some() && (w.tries > 3 || world.blocked(w.pos, 0.25));
            let far = w.speed * dt;
            let goes = |dir: Vec2| {
                let p = here + dir * far;
                let feet = Vec3::new(p.x, nav.stand_height(world, p), p.y);
                ((feet.y - w.pos.y).abs() < 0.6 && (leaves || !world.blocked(feet, 0.25))).then_some(feet)
            };
            // Where others leave no room they squeeze past.
            let aside = (dir + push * 1.5).normalize_or(dir);
            if let Some(feet) = goes(aside) {
                (w.pos, dir) = (feet, aside);
            } else if let Some(feet) = self.lives.as_ref().and_then(|_| goes(dir)) {
                w.pos = feet;
            } else if let (Some(l), Some(end)) = (&self.lives, w.route.last().copied()) {
                // Pushed out of the way: look again from here.
                w.route = way(Some(l), nav, here, end);
                (w.leg, w.stuck, w.tries) = (1, 0.3, w.tries.saturating_add(1));
            } else {
                // stuck on a wall: skip this leg
                w.leg += 1;
            }
            let want = dir.x.atan2(dir.y);
            let dy = wrap_pi(want - w.yaw);
            w.yaw = wrap_pi(w.yaw + dy.clamp(-4.0 * dt, 4.0 * dt));
        }
    }

    /// Basketball, when Eris has walker `i` in the mood for it. True when that
    /// takes care of this step.
    fn plays(&mut self, i: usize, dt: f32, world: &dyn WorldQuery) -> bool {
        let sent = self.at_leisure(i) && self.stands.plays(self.walkers[i].who);
        let word = self.word(i, Move::Play, sent, dt);
        let (w, Some(court)) = (&mut self.walkers[i], &mut self.stands.court) else { return false };
        let body = self.people.get_mut(i).and_then(|p| p.as_mut());
        let mut baller = body.and_then(|p| p.ball.as_mut().map(|b| (b, &p.body.person)));
        if let Some(Game { at_it: Some((t, long)) }) = &mut w.game {
            *t += dt;
            if word != Word::Stay {
                *long = *t;
            }
            let enough = t >= long;
            let on = match &mut baller {
                Some((b, _)) => {
                    if enough {
                        b.leave();
                    }
                    let on = b.step(dt, court, world, None);
                    let (at, yaw, v) = b.place();
                    (w.pos, w.yaw, w.speed) = (at, yaw, v.length());
                    on
                }
                None => !enough,
            };
            if !on {
                court.busy = false;
                w.game = None;
                w.body = Chooser::default();
                w.linger = 0.6;
                w.route.clear();
                self.stands.cast.used(w.who, 0.5);
            }
            return true;
        }
        if !sent || court.busy {
            if w.game.take().is_some() {
                w.route.clear();
                w.linger = 0.5;
            }
            return false;
        }
        let (here, line) = (Vec2::new(w.pos.x, w.pos.z), court.line());
        if w.game.is_none() {
            w.game = Some(Game { at_it: None });
            w.route = way(self.lives.as_ref(), &self.nav, here, Vec2::new(line.x, line.z));
            w.leg = 1;
            w.linger = 0.0;
        }
        if here.distance(Vec2::new(line.x, line.z)) > 2.5 && w.leg < w.route.len() {
            return false;
        }
        w.game = Some(Game { at_it: Some((0.0, 40.0 + 50.0 * w.rand())) });
        court.busy = true;
        w.body.step(&Senses { wish: Move::Play, ..Senses::default() }, true, 0.0);
        if let Some((b, person)) = baller {
            b.begin(person, w.pos.with_y(court.at.y), w.yaw, w.rng as u32);
        }
        true
    }

    /// What Eris has walker `i` do with the things around. True when that
    /// takes care of this step.
    fn errand(&mut self, i: usize, dt: f32, world: &dyn WorldQuery) -> bool {
        let sent = match self.walkers[i].aim {
            None | Some(Aim::Out) => self.stands.sent(self.walkers[i].who),
            Some(Aim::At(spot)) => Some(spot),
            Some(_) => None,
        };
        // The living town may have something else for them before they are done here.
        let other = self.lives.is_some() && self.walkers[i].errand.is_some_and(|e| sent != Some(e.spot));
        let word = self.word(i, Move::Use, sent.is_some() && !other, dt);
        let leisure = self.at_leisure(i);
        // One talks to somebody, not to the air.
        let alone = self.lives.as_ref().and_then(|l| l.talks_with(i)).is_some_and(|j| {
            let o = &self.walkers[j];
            o.inside.is_some() || o.pos.distance(self.walkers[i].pos) > 1.6
        });
        let w = &mut self.walkers[i];
        let hands = self.people.get_mut(i).and_then(|p| p.as_mut()).and_then(|p| p.hands.as_mut());
        if let Some(Errand { at_it: Some((t, long)), .. }) = &mut w.errand {
            w.speed = 0.0;
            match word {
                Word::Stay => {}
                Word::Finish => *long = hands.map_or(*t, |h| h.leave(*t)),
                // No time to finish: put it down and go.
                Word::Begin(_) => *long = hands.map_or(*t, |h| h.hurry(*t)),
            }
            *t += dt;
            if t >= long {
                if leisure {
                    self.stands.cast.used(w.who, 0.5);
                }
                w.errand = None;
                w.body = Chooser::default();
                w.linger = 0.6;
            }
            return true;
        }
        let Some(spot) = sent else {
            if w.errand.take().is_some() {
                w.route.clear();
                w.linger = 0.5;
            }
            return false;
        };
        let here = Vec2::new(w.pos.x, w.pos.z);
        let goal = Vec2::new(spot.enter.x, spot.enter.z);
        if w.errand.is_none_or(|e| e.spot != spot) {
            w.errand = Some(Errand { spot, at_it: None });
            w.route = way(self.lives.as_ref(), &self.nav, here, goal);
            w.leg = 1;
            w.linger = 0.0;
        }
        if w.leg + 1 < w.route.len() && !close_by(self.lives.as_ref(), here, goal) {
            return false;
        }
        // Round a table, not over it.
        let stand = &self.stands.stands[spot.stand];
        let by = if stand.knack.id == "cafe table" { round(here, goal, Vec2::new(stand.at.x, stand.at.z), 1.35) } else { goal };
        if by != goal {
            come_to(w, &self.nav, world, by, w.yaw, dt);
            return true;
        }
        if come_to(w, &self.nav, world, goal, spot.yaw, dt) {
            (w.pos, w.yaw) = (spot.enter, spot.yaw);
            if let (false, Some(l)) = (leisure, &mut self.lives) {
                l.there(i);
            }
            if alone {
                return true;
            }
            let stay = if leisure { 14.0 + 30.0 * w.rand() } else { STAYS };
            let long = hands.map_or(stay, |h| h.start(&self.stands, &spot, w.sling, stay));
            w.errand = Some(Errand { spot, at_it: Some((0.0, long)) });
            w.body.step(&Senses { wish: Move::Use, ..Senses::default() }, true, 0.0);
        }
        true
    }

    /// The living town goes on, and every walker hears what is next.
    fn lives_on(&mut self, dt: f32, world: &dyn WorldQuery, avoid: &[(Vec3, f32)]) {
        if self.lives.as_mut().is_some_and(|l| l.step(dt, self.hour)) {
            self.later(world);
        }
        let Some(lives) = &mut self.lives else { return };
        lives.makes_room(world, avoid, &self.fights.iter().map(|f| f.who).collect::<Vec<_>>());
        let now = self.stands.clock as f32;
        for (i, w) in self.walkers.iter_mut().enumerate() {
            w.aches = lives.aches(i);
            w.pale = lives.pale(i);
            w.marks = lives.marks(i);
            (w.sling, w.spares) = (lives.sling(i), lives.crutches(i));
            if self.fights.iter().any(|f| f.of(i).is_some()) || self.street.duels.iter().any(|d| d.who == i) {
                continue;
            }
            let eye = self.eye;
            if let Some(k) = self.downs.iter().position(|d| d.who == i) {
                // They lie there until somebody has fetched them, and nobody vanishes while
                // somebody looks.
                let gone = self.downs[k].stays && self.downs[k].time > 8.0 && lives.doing(i).2.is_none_or(|m| m != Mode::Walk) && w.pos.distance(eye) > UNSEEN;
                if gone {
                    let body = self.downs.swap_remove(k).gives_back();
                    if let Some(slot) = self.people.get_mut(i) {
                        *slot = body;
                    }
                    w.inside = Some(lives.doing(i).1);
                }
                continue;
            }
            let aim = lives.aim(i, w.pos, &mut self.stands);
            w.aim = Some(aim);
            self.stands.days.insert(w.who, lives.world.feels(lives.who[i]).over(w.shock_feels(now).all()).over(self.street.feels(i).unwrap_or(Feels::CALM).all()));
            if aim != Aim::Out && let Some(l) = self.stands.cast.get_mut(w.who).life.as_mut() {
                // Nothing on the plaza is for them now.
                l.needs.fill(0.0);
            }
            // Whoever is hurt badly enough to stay at a clinic was brought down to the hospital. Nobody
            // vanishes or appears while somebody looks.
            let ward = |stand: usize, stands: &Stands| stands.stands[stand].at.distance(eye) < UNSEEN;
            if let Some((spot, since)) = &mut w.bed {
                *since += dt;
                if ward(spot.stand, &self.stands) {
                    continue;
                }
                if !lives.is_healing(i) {
                    self.stands.free(spot, w.who);
                    w.bed = None;
                }
            } else if w.inside.is_some() && lives.is_healing(i) && self.beds.first().is_some_and(|b| !ward(*b, &self.stands)) {
                let from = self.stands.stands[self.beds[0]].at;
                w.bed = self.beds.iter().find_map(|b| self.stands.keep(*b, w.who, from)).map(|s| (s, 9.0 + 4.0 * i as f32));
            }
            match (w.inside, aim) {
                (Some(p), Aim::Inside(q)) if p == q => {}
                (None, Aim::Taken) if w.pos.distance(eye) < UNSEEN => {}
                (_, Aim::Taken) => w.inside = Some(lives.doing(i).1),
                (Some(p), _) => {
                    let door = lives.door(p);
                    w.pos = Vec3::new(door.at.x, self.nav.stand_height(world, door.at), door.at.y);
                    w.yaw = wrap_pi(door.yaw + std::f32::consts::PI);
                    (w.inside, w.goal, w.speed, w.linger) = (None, None, 0.0, 0.0);
                    w.route.clear();
                }
                (None, _) => {}
            }
        }
    }

    /// Whether walker `i` lies on the ground after a car hit them, or is getting up.
    pub fn is_down(&self, i: usize) -> bool {
        self.downs.iter().any(|d| d.who == i)
    }

    /// Where whoever a car can hit stands: number, place, speed and facing. Not who sits at
    /// something, plays or dances.
    pub fn on_foot(&self) -> impl Iterator<Item = (usize, Vec3, Vec3, f32)> + '_ {
        let busy = |i: usize| self.couple.as_ref().is_some_and(|c| c.who.contains(&i)) || self.meetings.iter().any(|m| m.active() && m.who.contains(&i));
        self.walkers.iter().enumerate().filter_map(move |(i, w)| {
            let at_it = w.errand.is_some_and(|e| e.at_it.is_some()) || w.game.is_some_and(|g| g.at_it.is_some());
            let there = w.inside.is_none() && !at_it && !busy(i) && !self.fighting(i) && !self.is_down(i);
            there.then(|| (i, w.pos, w.anim().velocity, w.yaw))
        })
    }

    /// A car hits walker `i` with `speed`, metres a second. What it does to them is the living
    /// town's, and stays.
    pub fn run_over(&mut self, i: usize, hit: Hit, speed: f32) {
        self.run_over_by(i, hit, speed, false);
    }

    /// A car hits walker `i` with `speed`, metres a second; `by_player` attributes the strike to
    /// the player in Eris when they drove the vehicle.
    pub fn run_over_by(&mut self, i: usize, hit: Hit, speed: f32, by_player: bool) {
        let incident_pos = self.walkers[i].pos;
        if !self.goes_down(i, hit) {
            return;
        }
        let incident = self.lives.as_mut().and_then(|l| {
            let ev = l.run_over_by(i, speed, by_player);
            let w = &mut self.walkers[i];
            w.aches = l.aches(i);
            w.pale = l.pale(i);
            w.marks = l.marks(i);
            (w.sling, w.spares) = (l.sling(i), l.crutches(i));
            ev
        });
        let severe = speed >= 8.0;
        self.cry_pain(i, severe);
        let clock = self.stands.clock as f32;
        self.react_witnesses_for(incident_pos, i, by_player, severe, clock, incident);
    }

    /// Something has hit walker `i`, whose body gives way to it: they stagger, or fall and lie
    /// there. False when there is no body for it yet.
    fn goes_down(&mut self, i: usize, hit: Hit) -> bool {
        let mut down = Down { who: i, hero: None, rests: None, phys: Physique::default(), vel: self.walkers[i].anim().velocity, time: 0.0, rest: 0.0, stays: false };
        if let Some(k) = self.street.duels.iter().position(|d| d.who == i) {
            let body = self.street.duels.swap_remove(k).gives_back();
            if let Some(slot) = self.people.get_mut(i) {
                *slot = body;
            }
        }
        if !self.people.is_empty() {
            // Nobody has seen those who are still being built.
            let Some(moves) = self.moves.clone() else { return false };
            let Some(p) = self.people[i].take() else { return false };
            (down.hero, down.rests) = lent_out(p, moves);
        }
        self.clears(i);
        down.phys.hit(hit);
        self.downs.push(down);
        true
    }

    /// Walker `i` is not at anything any more.
    fn clears(&mut self, i: usize) {
        self.cancel_meeting(i);
        let w = &mut self.walkers[i];
        (w.errand, w.game, w.goal, w.body, w.lies, w.was_lying, w.shock) = (None, None, None, Chooser::default(), None, false, None);
        w.route.clear();
    }

    /// What the living town knows of the wounds of walker `i` shows on them.
    fn shows_harm(&mut self, i: usize) {
        if let Some(l) = &self.lives {
            let w = &mut self.walkers[i];
            (w.aches, w.pale, w.marks, w.sling, w.spares) = (l.aches(i), l.pale(i), l.marks(i), l.sling(i), l.crutches(i));
        }
    }

    /// Reports a normal-walking 3D fall (`mover.lies()` transitioning `false -> true`) into Eris
    /// as a [`How::Fall`](foreplay_eris::living::wounds::How::Fall) accident with cooldown.
    fn sync_fall(&mut self, i: usize) {
        let now_lying = self.walkers[i].lies.is_some();
        let triggers = now_lying
            && !self.walkers[i].was_lying
            && self.walkers[i].fall_cool <= 0.0
            && self.walkers[i].inside.is_none()
            && !self.fighting(i)
            && !self.is_down(i);
        if triggers {
            let hard = (0.15 + 0.12 * self.walkers[i].speed.max(self.walkers[i].pace)).clamp(0.15, 0.42);
            if let Some(l) = &mut self.lives {
                l.fell(i, hard);
                if let Some(step) = l.steps.get_mut(i) {
                    step.fall(&l.world, &mut l.footing, l.who[i], self.walkers[i].pos);
                }
                let w = &mut self.walkers[i];
                w.aches = l.aches(i);
                w.pale = l.pale(i);
                w.marks = l.marks(i);
                (w.sling, w.spares) = (l.sling(i), l.crutches(i));
            }
            self.walkers[i].fall_cool = 4.0;
            self.cry_pain(i, hard >= 0.35);
        }
        self.walkers[i].was_lying = now_lying;
    }

    /// Alerts nearby active walkers (`<= 18 m`) to a real-time violent incident: cancels casual
    /// wandering/meetings briefly, turns them toward `incident_pos`, raises surprise/fear `Feels`,
    /// feeds spatial bystanders into Eris (`witness_harm`), and triggers a single rate-limited
    /// help cry on the nearest witness.
    pub fn react_witnesses(&mut self, incident_pos: Vec3, victim_idx: usize, severe: bool, t: f32) -> usize {
        self.react_witnesses_by(incident_pos, victim_idx, false, severe, t)
    }

    /// Same as [`Self::react_witnesses`], also passing whether the player caused the harm so
    /// Eris witnesses can record offender grudges and police reports.
    pub fn react_witnesses_by(
        &mut self,
        incident_pos: Vec3,
        victim_idx: usize,
        by_player: bool,
        severe: bool,
        t: f32,
    ) -> usize {
        self.react_witnesses_for(incident_pos, victim_idx, by_player, severe, t, None)
    }

    fn react_witnesses_for(
        &mut self,
        incident_pos: Vec3,
        victim_idx: usize,
        by_player: bool,
        severe: bool,
        t: f32,
        cause: Option<foreplay_eris::living::story::EventId>,
    ) -> usize {
        const WITNESS_REACH: f32 = 18.0;
        let duration = if severe { 4.5 } else { 2.8 };
        let strong = if severe { 0.95 } else { 0.65 };
        let mut eligible = Vec::new();
        for j in 0..self.walkers.len() {
            if j == victim_idx || self.fighting(j) || self.is_down(j) {
                continue;
            }
            let w = &self.walkers[j];
            if w.inside.is_some() || w.bed.is_some() || w.lies.is_some() {
                continue;
            }
            let dist = w.pos.distance(incident_pos);
            if dist <= WITNESS_REACH {
                eligible.push((dist, j));
            }
        }
        if eligible.is_empty() {
            return 0;
        }
        eligible.sort_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, j) in &eligible {
            self.cancel_meeting(j);
            let w = &mut self.walkers[j];
            if !w.sits() && w.game.is_none() {
                w.route.clear();
                w.speed = 0.0;
                w.linger = 0.0;
            }
            let to = incident_pos - w.pos;
            if to.x * to.x + to.z * to.z > 1e-4 {
                // Immediately start turning toward the incident; `step` completes the turn smoothly.
                let want = to.x.atan2(to.z);
                w.yaw = wrap_pi(w.yaw + wrap_pi(want - w.yaw).clamp(-1.2, 1.2));
            }
            w.shock = Some(WitnessShock { at: incident_pos, until: t + duration, strong });
            let shock_feels = w.shock_feels(t);
            let merged = self.stands.days.get(&w.who).copied().unwrap_or(Feels::CALM).over(shock_feels.all());
            self.stands.days.insert(w.who, merged);
            if let Some(l) = &mut self.lives {
                l.witness_harm(j, victim_idx, by_player, severe, cause);
            }
        }
        if self.witness_cry_cool <= 0.0 {
            let nearest = eligible[0].1;
            self.cry_help(nearest);
            self.witness_cry_cool = 3.5;
        }
        eligible.len()
    }

    /// Whoever a car has hit falls, lies there, and gets up if they can.
    fn downs_on(&mut self, dt: f32, world: &dyn WorldQuery) {
        let mut k = 0;
        while k < self.downs.len() {
            let d = &mut self.downs[k];
            let w = &mut self.walkers[d.who];
            d.stays |= self.lives.as_ref().is_some_and(|l| !l.can_stand(d.who));
            w.speed = 0.0;
            // Bodies fall in steps of their own.
            d.rest += dt;
            let mut push = Vec3::ZERO;
            while d.rest >= DT {
                d.rest -= DT;
                d.time += DT;
                let o = gives_way(&mut d.phys, d.hero.as_deref(), (w.pos, d.vel, w.yaw), world, d.time, d.stays);
                if let Some((p, yaw)) = o.feet.filter(|_| o.down || o.stood_up) {
                    (w.pos, w.yaw, d.vel) = (p, yaw, Vec3::ZERO);
                } else {
                    // Pushed, but on their feet.
                    push = o.push;
                    w.pos += (d.vel + push) * DT;
                    w.pos.y = self.nav.stand_height(world, Vec2::new(w.pos.x, w.pos.z));
                    d.vel *= 0.97;
                }
            }
            if d.phys.is_down() || d.time < 0.3 || push.length() > 0.1 {
                k += 1;
                continue;
            }
            let i = d.who;
            let body = self.downs.swap_remove(k).gives_back();
            if let Some(slot) = self.people.get_mut(i) {
                *slot = body;
            }
        }
    }

    fn fighting(&self, i: usize) -> bool {
        self.fights.iter().any(|f| f.of(i).is_some()) || self.street.duels.iter().any(|d| d.who == i)
    }

    /// Who has come to blows goes to an open spot and fights it out there; then the living town
    /// hears who won and what it cost, and both go their ways.
    fn fights_on(&mut self, dt: f32, world: &dyn WorldQuery, avoid: &[(Vec3, f32)]) {
        let mut new_incidents: Vec<(Vec3, usize, bool)> = Vec::new();
        let mut pain_events: Vec<(usize, bool)> = Vec::new();
        {
            let Some(lives) = &mut self.lives else { return };
            if let Some((left, two)) = &mut self.provoked {
                *left -= dt;
                if *left < 0.0 && let Some([mut a, mut b]) = two.or_else(|| lives.two_about()) {
                    // A fight belongs outside: whoever is out already is the one who starts it.
                    if lives.world.kind(lives.doing(a).1) == foreplay_eris::living::land::PlaceKind::Home {
                        (a, b) = (b, a);
                    }
                    lives.world.attacks(lives.who[a], lives.who[b]);
                    self.provoked = None;
                }
            }
            for who in lives.brawls() {
                if self.fights.iter().any(|f| f.who.iter().any(|w| who.contains(w))) {
                    continue;
                }
                let ready = |i: usize| {
                    let w = &self.walkers[i];
                    let Some(Aim::Fights(at, yaw)) = w.aim else { return false };
                    w.inside.is_none() && w.errand.is_none() && w.game.is_none() && Vec2::new(w.pos.x, w.pos.z).distance(at) < 0.06 && wrap_pi(yaw - w.yaw).abs() < 0.05
                };
                let bodies = !self.people.is_empty();
                for i in who {
                    if let Some(Some(p)) = self.people.get_mut(i) {
                        p.body.remembers = true;
                    }
                }
                if !who.into_iter().all(ready) || bodies && (self.moves.is_none() || who.iter().any(|i| self.people[*i].is_none())) {
                    continue;
                }
                let two = who.map(|i| {
                    let (strength, bold) = lives.mettle(i);
                    Fighter { at: self.walkers[i].pos, yaw: self.walkers[i].yaw, strength, bold }
                });
                let mut brawl = Brawl::new(two, self.walkers[who[0]].rng);
                let mut rests = [None, None];
                if let Some(moves) = self.moves.as_ref().filter(|_| bodies) {
                    for (k, i) in who.into_iter().enumerate() {
                        let Some(PersonBody { body, mover, hands, ball, partner, .. }) = self.people[i].take() else { continue };
                        let mut body = *body.into_inner();
                        body.changes_hands();
                        brawl.heroes[k] = Hero::of_person(body, moves.clone()).map(Box::new);
                        rests[k] = Some(Rests { mover, hands, ball, partner });
                    }
                }
                for i in who {
                    Self::cancel_meeting_fields(
                        &mut self.meetings,
                        &mut self.prewarmer,
                        &mut self.stands.cast,
                        &mut self.walkers,
                        i,
                    );
                    (self.walkers[i].goal, self.walkers[i].body, self.walkers[i].shock) = (None, Chooser::default(), None);
                    self.walkers[i].route.clear();
                }
                let mid = self.walkers[who[0]].pos.lerp(self.walkers[who[1]].pos, 0.5);
                new_incidents.push((mid, who[0], false));
                self.fights.push(Fight { who, brawl, rests, in_it: [true; 2], told: false, last_landed: [0, 0], last_down: [false, false] });
            }
            for f in &mut self.fights {
                f.brawl.step(dt, world, avoid);
                for k in 0..2 {
                    let now_down = f.brawl.is_down(k);
                    if now_down && !f.last_down[k] {
                        pain_events.push((f.who[k], true));
                        new_incidents.push((f.brawl.place(k).0, f.who[k], true));
                    } else if f.brawl.landed[k] > f.last_landed[k] {
                        let hard = f.brawl.blows.iter().rev().find(|(who, _)| *who == k).map_or(0.0, |(_, b)| b.hard);
                        if hard >= 0.25 {
                            pain_events.push((f.who[k], false));
                        }
                    }
                    f.last_landed[k] = f.brawl.landed[k];
                    f.last_down[k] = now_down;
                }
                if let (false, Some(o)) = (f.told, f.brawl.outcome()) {
                    f.told = true;
                    let blows: Vec<_> = f.brawl.blows.iter().map(|b| (f.who[b.0], b.1)).collect();
                    lives.fought(f.who[o.won], f.who[1 - o.won], o.hurts, &blows);
                    for i in f.who {
                        let w = &mut self.walkers[i];
                        w.aches = lives.aches(i);
                        w.pale = lives.pale(i);
                        w.marks = lives.marks(i);
                        (w.sling, w.spares) = (lives.sling(i), lives.crutches(i));
                    }
                }
                for k in 0..2 {
                    if !f.in_it[k] {
                        continue;
                    }
                    let w = &mut self.walkers[f.who[k]];
                    (w.pos, w.yaw, w.speed) = f.brawl.place(k);
                    if f.brawl.is_free(k) {
                        f.in_it[k] = false;
                        w.speed = 0.0;
                        if let Some(p) = f.gives_back(k) {
                            self.people[f.who[k]] = Some(p);
                        }
                    }
                }
            }
            self.fights.retain(|f| f.in_it.contains(&true));
        }
        for (who, severe) in pain_events {
            self.cry_pain(who, severe);
        }
        let clock = self.stands.clock as f32;
        for (pos, victim, severe) in new_incidents {
            self.react_witnesses(pos, victim, severe, clock);
        }
    }

    /// Nothing calls walker `i`: they may use, play and dance as they like.
    fn at_leisure(&self, i: usize) -> bool {
        matches!(self.walkers[i].aim, None | Some(Aim::Out))
    }

    /// Sets walker `i` of the living town on the way to a door, or out to the plaza. True when
    /// that takes care of this step.
    fn goes_home(&mut self, i: usize, dt: f32, world: &dyn WorldQuery) -> bool {
        let (w, Some(lives)) = (&mut self.walkers[i], &mut self.lives) else { return false };
        let here = Vec2::new(w.pos.x, w.pos.z);
        match w.aim {
            Some(aim @ Aim::Inside(place)) => {
                let door = lives.door(place);
                if w.goal != Some(aim) || w.leg >= w.route.len() {
                    (w.goal, w.leg, w.linger) = (Some(aim), 1, 0.0);
                    w.route = way(Some(lives), &self.nav, here, door.at);
                }
                if w.leg + 1 < w.route.len() && !close_by(Some(lives), here, door.at) {
                    return false;
                }
                if come_to(w, &self.nav, world, door.at, door.yaw, dt) {
                    (w.inside, w.goal) = (Some(place), None);
                    lives.there(i);
                }
                true
            }
            Some(aim @ Aim::Fights(at, yaw)) => {
                if w.goal != Some(aim) || w.leg >= w.route.len() {
                    (w.goal, w.leg, w.linger) = (Some(aim), 1, 0.0);
                    w.route = way(Some(lives), &self.nav, here, at);
                }
                if w.leg + 1 < w.route.len() && !close_by(Some(lives), here, at) {
                    return false;
                }
                come_to(w, &self.nav, world, at, yaw, dt);
                true
            }
            Some(aim @ Aim::Out) => {
                if lives.on_plaza(w.pos) {
                    lives.there(i);
                }
                if w.goal != Some(aim) {
                    let to = lives.about(w.rand(), w.rand());
                    (w.goal, w.leg, w.linger) = (Some(aim), 1, 0.0);
                    w.route = way(Some(lives), &self.nav, here, to);
                }
                false
            }
            _ => false,
        }
    }

    /// What walker `i` is told about `doing` ([`Chooser`]), which they still
    /// want or not. Only whoever is in it is told anything: on the way there
    /// is still walking.
    fn word(&mut self, i: usize, doing: Move, wants: bool, dt: f32) -> Word {
        let danger = self.stands.cast.feels(self.walkers[i].who).afraid > 0.3;
        let w = &mut self.walkers[i];
        if w.body.now() != doing {
            return Word::Stay;
        }
        w.body.step(&Senses { wish: if wants { doing } else { Move::Walk }, danger, ..Senses::default() }, false, dt)
    }

    /// How walker `i` is built, once they have a body.
    fn build(&self, i: usize) -> Option<foreplay_motion::duo::Build> {
        self.people.get(i)?.as_ref()?.partner.as_ref().map(|p| p.build.clone())
    }

    /// While there is music, two who want company and have nothing better to do
    /// go and dance.
    fn pair_up(&mut self, dt: f32) {
        self.rests -= dt;
        let Some(music) = self.stands.music.or(self.stands.soon).filter(|_| self.couple.is_none() && self.rests <= 0.0) else { return };
        // Not every step: it takes looking around.
        self.rests = 1.0;
        let lonely = |w: &Walker| self.stands.cast.get(w.who).life.as_ref().is_some_and(|l| l.age >= 16.0 && l.needs[COMPANY as usize] > 0.15);
        let mut free: Vec<(f32, usize)> = (0..self.walkers.len())
            .map(|i| (self.walkers[i].pos.distance(music.floor), i))
            // Not before both have a body to dance with.
            .filter(|(d, i)| *d < DANCE_FROM && (self.people.is_empty() || self.build(*i).is_some()) && self.walkers[*i].inside.is_none() && self.at_leisure(*i) && self.walkers[*i].errand.is_none() && self.walkers[*i].game.is_none() && self.meeting_of(*i).is_none() && lonely(&self.walkers[*i]))
            .collect();
        free.sort_by(|a, b| a.0.total_cmp(&b.0));
        let [(_, a), (_, b), ..] = free[..] else { return };
        let couple = Couple::new([a, b], &music, self.build(a).zip(self.build(b)).map(|(a, b)| [a, b]));
        for (k, i) in [a, b].into_iter().enumerate() {
            let w = &mut self.walkers[i];
            let to = couple.place(k).0;
            w.route = way(self.lives.as_ref(), &self.nav, Vec2::new(w.pos.x, w.pos.z), Vec2::new(to.x, to.z));
            (w.leg, w.linger) = (1, 0.0);
        }
        self.couple = Some(couple);
    }

    /// True when walker `i` dances, or takes the last steps to it.
    fn dances(&mut self, i: usize, dt: f32, world: &dyn WorldQuery) -> bool {
        let Some(k) = self.couple.as_ref().and_then(|c| c.who.iter().position(|w| *w == i)) else { return false };
        let word = self.word(i, Move::Dance, self.stands.music.is_some(), dt);
        let Some(c) = &mut self.couple else { return false };
        let clock = self.stands.clock;
        if c.dances() {
            if matches!(word, Word::Begin(_)) {
                // Frightened: they let go of each other.
                self.part(12.0);
                return false;
            }
            // The leader's turn moves both.
            if k == 0 {
                match c.step(clock, word == Word::Stay) {
                    Some(at) => {
                        for (k, p) in at.into_iter().enumerate() {
                            let w = &mut self.walkers[c.who[k]];
                            (w.pos, w.yaw, w.speed) = (p, c.yaw(k), 0.0);
                        }
                    }
                    None => {
                        for i in c.who {
                            if let Some(l) = self.stands.cast.get_mut(self.walkers[i].who).life.as_mut() {
                                // Good for now, but the next waltz or the one after may tempt them.
                                l.needs[COMPANY as usize] = 0.1;
                            }
                        }
                        self.part(20.0);
                    }
                }
            }
            return true;
        }
        c.since += 0.5 * dt;
        if self.stands.music.or(self.stands.soon).is_none() || c.since > 150.0 {
            self.part(5.0);
            return false;
        }
        let (to, yaw) = c.place(k);
        let w = &mut self.walkers[i];
        let goal = Vec2::new(to.x, to.z);
        if w.leg + 1 < w.route.len() && !close_by(self.lives.as_ref(), Vec2::new(w.pos.x, w.pos.z), goal) {
            return false;
        }
        let there = come_to(w, &self.nav, world, goal, yaw, dt);
        let other = &self.walkers[c.who[1 - k]];
        let (at, facing) = c.place(1 - k);
        if there && other.pos.with_y(at.y).distance(at) < 0.04 && wrap_pi(other.yaw - facing).abs() < 0.03 && let Some(m) = &self.stands.music {
            let of = |k: usize| self.people.get(c.who[k])?.as_ref()?.partner.as_ref().map(|p| p.build.clone());
            let builds = of(0).zip(of(1)).map(|(a, b)| [a, b]);
            let (enough, seed) = (45.0 + 60.0 * self.walkers[i].rand(), self.walkers[i].rng as u32);
            c.begin(m, builds, clock, enough, seed);
            for i in c.who {
                self.walkers[i].body.step(&Senses { wish: Move::Dance, ..Senses::default() }, true, 0.0);
            }
        }
        true
    }

    /// The two go their own ways, and nobody dances for `rests` seconds.
    fn part(&mut self, rests: f32) {
        for i in self.couple.take().into_iter().flat_map(|c| c.who) {
            let w = &mut self.walkers[i];
            w.route.clear();
            w.linger = 0.6;
            w.body = Chooser::default();
        }
        self.rests = rests;
    }

    fn meeting_of(&self, i: usize) -> Option<(usize, usize)> {
        self.meetings.iter().enumerate().find_map(|(idx, m)| m.who.iter().position(|w| *w == i).map(|k| (idx, k)))
    }

    fn cancel_meeting_fields(
        meetings: &mut Vec<Meeting>,
        prewarmer: &mut VoicePrewarmer,
        cast: &mut foreplay_eris::cast::Cast,
        walkers: &mut [Walker],
        i: usize,
    ) {
        let Some(idx) = meetings.iter().position(|m| m.who.contains(&i)) else { return };
        let mut m = meetings.swap_remove(idx);
        if let Some(key) = m.prewarm_key.take() {
            prewarmer.cancel_approach(key);
        }
        cast.end_meeting(walkers[m.who[0]].who);
        for w_idx in m.who {
            let w = &mut walkers[w_idx];
            w.route.clear();
            w.linger = 0.4;
            w.speed = 0.0;
        }
    }

    fn cancel_meeting(&mut self, i: usize) {
        Self::cancel_meeting_fields(
            &mut self.meetings,
            &mut self.prewarmer,
            &mut self.stands.cast,
            &mut self.walkers,
            i,
        );
    }

    fn can_meet(&self, i: usize) -> bool {
        let w = &self.walkers[i];
        w.inside.is_none()
            && !self.fighting(i)
            && !self.is_down(i)
            && w.lies.is_none()
            && self.at_leisure(i)
            && w.game.is_none()
            && w.errand.is_none_or(|e| e.at_it.is_none())
            && !self.couple.as_ref().is_some_and(|c| c.who.contains(&i))
            && (self.people.is_empty() || self.build(i).is_some())
    }

    /// Synchronises [`Self::meetings`] with Eris [`Deed::Meet`] orders: cancels immediately when
    /// `Deed::Meet` ends or either partner is interrupted, and creates new meetings for paired
    /// walkers on clear, level ground.
    fn meetings_on(&mut self, world: &dyn WorldQuery) {
        let mut idx = 0;
        while idx < self.meetings.len() {
            let m = &self.meetings[idx];
            let [a, b] = m.who;
            let [wa, wb] = [self.walkers[a].who, self.walkers[b].who];
            let still = self.can_meet(a)
                && self.can_meet(b)
                && self.stands.cast.order(wa).deed == Deed::Meet(wb, m.social)
                && self.stands.cast.order(wb).deed == Deed::Meet(wa, m.social)
                && (m.active() || m.since < 20.0);
            if !still {
                let mut m = self.meetings.swap_remove(idx);
                if let Some(key) = m.prewarm_key.take() {
                    self.prewarmer.cancel_approach(key);
                }
                self.stands.cast.end_meeting(wa);
                for w_idx in m.who {
                    let w = &mut self.walkers[w_idx];
                    w.route.clear();
                    w.linger = 0.4;
                    w.speed = 0.0;
                }
            } else {
                idx += 1;
            }
        }

        let n = self.walkers.len();
        for a in 0..n {
            if self.meeting_of(a).is_some() || !self.can_meet(a) {
                continue;
            }
            let wa = self.walkers[a].who;
            let Deed::Meet(other_who, social) = self.stands.cast.order(wa).deed else { continue };
            let Some(b) = self.walkers.iter().position(|w| w.who == other_who) else { continue };
            if a >= b || self.meeting_of(b).is_some() || !self.can_meet(b) {
                continue;
            }
            if self.stands.cast.order(other_who).deed != Deed::Meet(wa, social) {
                continue;
            }
            let (pa, pb) = (self.walkers[a].pos, self.walkers[b].pos);
            let dir = (pb - pa).with_y(0.0).normalize_or(Vec3::Z);
            let mid2 = Vec2::new(0.5 * (pa.x + pb.x), 0.5 * (pa.z + pb.z));
            let mid = Vec3::new(mid2.x, self.nav.stand_height(world, mid2), mid2.y);
            let yaw = if social == Social::HoldHands {
                (-dir.z).atan2(dir.x)
            } else {
                dir.x.atan2(dir.z)
            };
            let builds = self.build(a).zip(self.build(b)).map(|(ba, bb)| [ba, bb]);
            let m = Meeting::new([a, b], social, mid, yaw, builds);
            let clear = [0, 1].into_iter().all(|k| {
                let p = m.place(k).0;
                let y = self.nav.stand_height(world, Vec2::new(p.x, p.z));
                (y - mid.y).abs() < 0.25 && !world.blocked(p.with_y(y), 0.25)
            });
            if !clear {
                continue;
            }
            for (k, w_idx) in [a, b].into_iter().enumerate() {
                let w = &mut self.walkers[w_idx];
                w.errand = None;
                let to = m.place(k).0;
                w.route = way(self.lives.as_ref(), &self.nav, Vec2::new(w.pos.x, w.pos.z), Vec2::new(to.x, to.z));
                (w.leg, w.linger) = (1, 0.0);
            }
            self.meetings.push(m);
        }
    }

    /// True when walker `i` is in or approaching a dyadic Eris [`Deed::Meet`] [`Duo`].
    fn meets(&mut self, i: usize, dt: f32, world: &dyn WorldQuery) -> bool {
        let Some((idx, k)) = self.meeting_of(i) else { return false };
        if self.meetings[idx].active() {
            if k == 0 {
                let clock = self.stands.clock;
                let who = self.meetings[idx].who;
                let at = self.meetings[idx].step(clock);
                for (slot, (p, yaw)) in at.into_iter().enumerate() {
                    let w = &mut self.walkers[who[slot]];
                    let y = self.nav.stand_height(world, Vec2::new(p.x, p.z));
                    (w.pos, w.yaw, w.speed) = (p.with_y(y), yaw, 0.0);
                }
            }
            return true;
        }
        self.meetings[idx].since += 0.5 * dt;
        let (to, yaw) = self.meetings[idx].place(k);
        let who = self.meetings[idx].who;
        let other_place = self.meetings[idx].place(1 - k);
        let w = &mut self.walkers[i];
        let goal = Vec2::new(to.x, to.z);
        if w.leg + 1 < w.route.len() && !close_by(self.lives.as_ref(), Vec2::new(w.pos.x, w.pos.z), goal) {
            return false;
        }
        let there = come_to(w, &self.nav, world, goal, yaw, dt);
        let other = &self.walkers[who[1 - k]];
        let (at, facing) = other_place;
        if there && other.pos.with_y(at.y).distance(at) < 0.06 && wrap_pi(other.yaw - facing).abs() < 0.06 {
            let builds = self.build(who[0]).zip(self.build(who[1])).map(|(a, b)| [a, b]);
            let (clock, seed) = (self.stands.clock, self.walkers[who[0]].rng as u32);
            self.meetings[idx].begin(builds, clock, seed);
            self.stands.cast.begin_meeting(self.walkers[who[0]].who);
        }
        true
    }

    /// A spot within `reach` of `at` for the player, until [`Stands::left`].
    /// Whoever is at one, or about to sit down, keeps it; one who has only set
    /// off towards it looks for another.
    pub fn spot_for_player(&mut self, at: Vec3, reach: f32) -> Option<Spot> {
        if let Some(s) = self.stands.taken_by_player(at, reach) {
            return Some(s);
        }
        for (i, w) in self.walkers.iter_mut().enumerate() {
            let Some(Errand { spot, at_it: None }) = w.errand else { continue };
            if spot.enter.distance(at) > reach || w.pos.distance(spot.enter) < 1.5 {
                continue;
            }
            match &mut self.lives {
                // Eris keeps this one for them, and finds them another.
                Some(l) if w.aim == Some(Aim::At(spot)) => l.lets_go(i, &mut self.stands),
                _ => self.stands.cast.makes_way(w.who),
            }
            w.errand = None;
            w.route.clear();
            w.linger = 0.5;
            if let Some(s) = self.stands.taken_by_player(at, reach) {
                return Some(s);
            }
        }
        None
    }

    /// The spots that somebody is at now.
    pub(super) fn taken(&self) -> Vec<Spot> {
        self.walkers.iter().filter_map(|w| w.errand.filter(|e| e.at_it.is_some()).map(|e| e.spot)).collect()
    }

    fn poll(&mut self) {
        if let Some(rx) = &self.people_rx {
            let wait = std::env::var_os("FP_WAIT_MODELS").is_some();
            loop {
                // The worker hangs up once everyone is dressed.
                let got = if wait { rx.recv().ok() } else { rx.try_recv().ok() };
                let Some((i, p)) = got else { break };
                let p = match p {
                    Comes::Body(p) => *p,
                    Comes::Clothes(c) => {
                        if let Some(Some(p)) = self.people.get_mut(i) {
                            p.body.change_into(*c);
                        } else if let Some(b) = lent(&mut self.fights, &mut self.downs, &mut self.street.duels, i) {
                            b.change_into(*c);
                        }
                        continue;
                    }
                    Comes::Hair(h) => {
                        if let Some(Some(p)) = self.people.get_mut(i) {
                            p.body.grows(*h);
                        } else if let Some(b) = lent(&mut self.fights, &mut self.downs, &mut self.street.duels, i) {
                            b.grows(*h);
                        }
                        continue;
                    }
                    Comes::Moves(m) => {
                        self.moves = Some(m);
                        continue;
                    }
                };
                if let Some(slot) = self.people.get_mut(i) {
                    if let Some(l) = self.stands.cast.get_mut(self.walkers[i].who).life.as_mut() {
                        l.age = p.body.age();
                    }
                    if let Some(l) = &mut self.lives {
                        l.is_called(i, None, Some(p.body.age()));
                    }
                    *slot = Some(p);
                }
            }
        }
        let Some(rx) = &self.rx else { return };
        let wait = std::env::var_os("FP_WAIT_MODELS").is_some();
        loop {
            let got = if wait && self.heroes.iter().any(Option::is_none) { rx.recv().ok() } else { rx.try_recv().ok() };
            let Some((i, h)) = got else { break };
            self.heroes[i] = Some(h);
        }
    }

    /// Bodies for this frame (island meshes and imported textured models).
    pub fn draws(&mut self, eye: Vec3, world: &(dyn WorldQuery + Sync), t: f32) -> (Vec<DynDraw>, Vec<TexturedDraw>) {
        self.poll();
        self.frame += 1;
        self.eye = eye;
        let mut out = self.stands.draws(eye, &self.taken());
        if let Some(b) = &mut self.stands.band {
            out.extend(b.draws(eye, self.stands.clock, t));
        }
        let mut tex = Vec::new();
        // everybody has a body of their own, so they can take their poses side by side
        let aside = self.aside;
        let (voices, stream_voices, stream_faces, heard) = (
            &self.voices,
            &self.stream_voices,
            &self.stream_faces,
            self.stands.clock - f64::from(self.sound_lag),
        );
        let (frame, stands, couple, meetings) = (self.frame, &self.stands, self.couple.as_ref().filter(|c| c.dances()), &self.meetings);
        let mut posed: Vec<Vec<DynDraw>> = vec![Vec::new(); self.walkers.len()];
        let abed: Vec<Option<Walker>> = self.walkers.iter().map(Walker::abed).collect();
        {
            let shown = self.walkers.iter().zip(&abed).map(|(w, b)| b.as_ref().unwrap_or(w));
            let jobs = shown.zip(&mut self.people).zip(&mut self.lods).zip(&mut posed).enumerate();
            let jobs = jobs.filter_map(|(i, (((w, body), lod), out))| Some((i, w, body.as_mut()?, lod, out)));
            let near = jobs.filter(|(_, w, ..)| w.inside.is_none() && w.pos.distance(eye) <= SEEN);
            let work = |(i, w, body, lod, out): (usize, &Walker, &mut PersonBody, &mut Option<Lod>, &mut Vec<DynDraw>)| {
                let d = w.pos.distance(eye);
                let streaming = stream_voices
                    .get(i)
                    .filter(|sv| sv.is_talking())
                    .and_then(|_| stream_faces.get(i))
                    .copied();
                body.body.says = blend_stream_face(voices[i].face(heard), streaming);
                let meeting = meetings.iter().find_map(|m| if m.active() { m.who.iter().position(|w| *w == i).map(|k| (m, k)) } else { None });
                *out = body.draws(w, d, (frame + i as u64) % every(d) == 0, lod, &Around { stands, world, dance: couple.and_then(|c| Some((c, c.who.iter().position(|w| *w == i)?))), meeting, aside }, i, t);
            };
            match crate::workers::pool() {
                Some(p) => p.scope(|s| {
                    for job in near {
                        s.spawn(move |_| work(job));
                    }
                }),
                None => near.for_each(work),
            }
        }
        for d in &mut self.downs {
            let w = &self.walkers[d.who];
            let far = w.pos.distance(eye);
            if far > SEEN {
                continue;
            }
            if let Some(p) = d.hero.as_mut().and_then(|h| h.person.as_mut()) {
                p.body.seen_from(far);
            }
            out.extend(d.draws(w, world, t));
            let a = w.anim();
            if let Some(r) = &mut d.rests {
                r.mover.follow(a.pos.to_array(), a.yaw, [0.0; 3], 1.0 / 60.0);
            }
        }
        for d in &mut self.street.duels {
            let w = &self.walkers[d.who];
            if w.pos.distance(eye) <= SEEN {
                out.extend(d.draws(w, eye, world, t));
            }
        }
        for f in &mut self.fights {
            if self.walkers[f.who[0]].pos.distance(eye) > SEEN {
                continue;
            }
            for (k, i) in f.who.into_iter().enumerate() {
                if let Some(b) = f.brawl.body(k) {
                    b.seen_from(self.walkers[i].pos.distance(eye));
                    apply_harm_visuals(b, &self.walkers[i]);
                }
            }
            out.extend(f.brawl.draws(world, t));
            // Their own way of walking comes along, so that it is where they are afterwards.
            for k in 0..2 {
                let a = self.walkers[f.who[k]].anim();
                if let Some(r) = &mut f.rests[k] {
                    r.mover.follow(a.pos.to_array(), a.yaw, a.velocity.to_array(), 1.0 / 60.0);
                }
            }
        }
        for i in 0..self.walkers.len() {
            if abed[i].is_some() {
                out.append(&mut posed[i]);
                continue;
            }
            let d = self.walkers[i].pos.distance(eye);
            let body = self.people.get(i).and_then(|p| p.as_ref()).filter(|_| d <= SEEN);
            // Not where they fell before anybody looked away.
            self.walkers[i].lies = body.and_then(|p| p.mover.lies()).map(|(at, yaw)| (Vec3::from(at), yaw)).filter(|(at, _)| (*at - self.walkers[i].pos).with_y(0.0).length() < 3.0);
            self.sync_fall(i);
            let w = &self.walkers[i];
            if d > SEEN || w.inside.is_some() {
                continue;
            }
            if self.people.get(i).is_some_and(Option::is_some) {
                out.append(&mut posed[i]);
                continue;
            }
            let every = every(d);
            if self.persona_people() {
                // people still building: draw nobody rather than mix in the old models
                continue;
            }
            let Some(hero) = self.heroes[i].as_mut() else { continue };
            let a = w.anim();
            if self.lods[i].is_none() || (self.frame + i as u64) % every == 0 {
                let draws = hero.pose(&a, world, t);
                let tx = hero.textured();
                out.extend(draws.iter().cloned());
                tex.extend(tx.iter().cloned());
                self.lods[i] = Some(Lod { draws, textured: tx, at: (a.pos, a.yaw) });
            } else if let Some(l) = &self.lods[i] {
                let old = Mat4::from_rotation_translation(Quat::from_rotation_y(l.at.1), l.at.0);
                let new = Mat4::from_rotation_translation(Quat::from_rotation_y(a.yaw), a.pos);
                let dm = new * old.inverse();
                out.extend(l.draws.iter().map(|dd| DynDraw { skin: None, mesh: dd.mesh.clone(), model: dm * dd.model }));
                tex.extend(l.textured.iter().map(|td| TexturedDraw { model: dm * td.model, ..td.clone() }));
            }
        }
        (out, tex)
    }
}

/// Whoever looks from further off does not see who lies in the hospital, metres.
const UNSEEN: f32 = 45.0;

/// Where a voice comes from, over the ground (m).
const MOUTH: f32 = 1.5;
/// Nobody further off than this is drawn, metres.
const SEEN: f32 = 110.0;

/// Someone `d` metres off takes a new pose every so many frames.
fn every(d: f32) -> u64 {
    if d < 30.0 { 1 } else { 3 }
}

/// What the worker sends.
enum Comes {
    Body(Box<PersonBody>),
    Clothes(Box<Clothed>),
    Moves(Arc<Database>),
    /// More hair, for who comes close.
    Hair(Box<Tresses>),
}

/// Half the thickness of the grip of a crutch, metres ([`crutches`](super::crutches)).
const GRIP: f32 = 0.017;

struct PersonBody {
    body: Away<Box<GamePerson>>,
    mover: Mover,
    hands: Option<Hands>,
    ball: Option<Baller>,
    /// For dancing with somebody.
    partner: Option<Partner>,
    last_t: Option<f32>,
    crutches: Option<Pair>,
    /// The last pose that was made beside the game, and where they were then.
    fresh: Arc<Mutex<Option<Lod>>>,
}

/// What of a [`PersonBody`] a fight has no use for.
struct Rests {
    mover: Mover,
    hands: Option<Hands>,
    ball: Option<Baller>,
    partner: Option<Partner>,
}

impl Fight {
    /// Which of the two walker `i` is, while they are in it.
    fn of(&self, i: usize) -> Option<usize> {
        (0..2).find(|k| self.who[*k] == i && self.in_it[*k])
    }

    /// The body of fighter `k` for the crowd to move again.
    fn gives_back(&mut self, k: usize) -> Option<PersonBody> {
        let mut body = *self.brawl.heroes[k].take()?.person.take()?.body.into_inner();
        let Rests { mover, hands, ball, partner } = self.rests[k].take()?;
        body.changes_hands();
        body.remembers = false;
        Some(PersonBody::new(body, mover, hands, ball, partner))
    }
}

/// The body of somebody whom something else than the crowd moves now, and what it leaves behind.
fn lent_out(p: PersonBody, moves: Arc<Database>) -> (Option<Box<Hero>>, Option<Rests>) {
    let PersonBody { body, mover, hands, ball, partner, .. } = p;
    let mut body = *body.into_inner();
    body.remembers = true;
    body.changes_hands();
    (Hero::of_person(body, moves).map(Box::new), Some(Rests { mover, hands, ball, partner }))
}

/// The same body for the crowd to move again.
fn given_back(hero: Box<Hero>, rests: Rests) -> Option<PersonBody> {
    let mut body = *hero.person?.body.into_inner();
    let Rests { mover, hands, ball, partner } = rests;
    body.changes_hands();
    body.remembers = false;
    Some(PersonBody::new(body, mover, hands, ball, partner))
}

/// The body of walker `i` while a fight or a fall moves it.
fn lent<'a>(fights: &'a mut [Fight], downs: &'a mut [Down], duels: &'a mut [blows::Duel], i: usize) -> Option<&'a mut GamePerson> {
    let fights = fights.iter_mut().find_map(|f| f.of(i).and_then(|k| f.brawl.body(k)));
    let duels = duels.iter_mut().find(|d| d.who == i);
    fights.or_else(|| duels?.body()).or_else(|| Some(&mut downs.iter_mut().find(|d| d.who == i)?.hero.as_mut()?.person.as_mut()?.body))
}

/// Unconditionally refreshes skin pallor, injury marks, and arm sling on `body` from `w`.
fn apply_harm_visuals(body: &mut GamePerson, w: &Walker) {
    body.pales(w.pale);
    body.marked(&w.marks);
    body.slung(w.sling);
}

impl Down {
    /// The body for the crowd to move again.
    fn gives_back(self) -> Option<PersonBody> {
        given_back(self.hero?, self.rests?)
    }

    /// The body as it falls, lies and gets up, at game time `t`.
    fn draws(&mut self, w: &Walker, world: &(dyn WorldQuery + Sync), t: f32) -> Vec<DynDraw> {
        let Some(h) = &mut self.hero else { return Vec::new() };
        if let Some(p) = h.person.as_mut() {
            apply_harm_visuals(&mut p.body, w);
        }
        h.set_held(Held::None);
        h.set_fight(None);
        h.set_look_at(None);
        h.limb_ik = None;
        h.pose_with(&w.anim(), world, t, Some(&mut self.phys))
    }
}

/// What a walker finds around them.
struct Around<'a> {
    stands: &'a Stands,
    world: &'a (dyn WorldQuery + Sync),
    /// They dance now: with whom, and which of the two they are.
    dance: Option<(&'a Couple, usize)>,
    /// They meet somebody now under Eris [`Deed::Meet`]: which meeting, and which partner.
    meeting: Option<(&'a Meeting, usize)>,
    /// [`Crowd::aside`].
    aside: bool,
}

impl PersonBody {
    fn new(body: GamePerson, mover: Mover, hands: Option<Hands>, ball: Option<Baller>, partner: Option<Partner>) -> Self {
        Self { body: Away::new(Box::new(body)), mover, hands, ball, partner, last_t: None, crutches: None, fresh: Arc::default() }
    }

    /// Walker `w`, number `i`, `d` metres from the eye: in a `fresh` pose, or in the last one moved along.
    fn draws(&mut self, w: &Walker, d: f32, fresh: bool, lod: &mut Option<Lod>, around: &Around, i: usize, t: f32) -> Vec<DynDraw> {
        let Around { stands, world, dance, meeting, aside } = *around;
        let a = w.anim();
        let dt = self.last_t.map_or(0.0, |l| (t - l).clamp(0.0, 0.25));
        // Whoever nobody has drawn for a while has no last pose to show.
        let seen = self.last_t.is_some_and(|l| (0.0..0.25).contains(&(t - l)));
        self.last_t = Some(t);
        let using_thing = w.errand.is_some_and(|e| e.at_it.is_some());
        let in_game = w.game.is_some_and(|g| g.at_it.is_some());
        let busy = using_thing || in_game || dance.is_some() || meeting.is_some();
        // Here once the last pose is made.
        let _: &GamePerson = &self.body;
        let made = self.fresh.lock().unwrap_or_else(PoisonError::into_inner).take();
        // Always refresh wounds, pallor, and slings regardless of busy/bed/sitting/dancing state.
        apply_harm_visuals(&mut self.body, w);
        let mood = stands.mood(w.who).over(w.shock_feels(stands.clock as f32).all());
        let spares = w.spares.filter(|_| !busy);
        if w.spares != self.crutches.as_ref().map(|c| c.left) || spares.is_none() {
            self.mover.on_crutches(&self.body.person, None, 0.0);
        }
        if let Some(left) = w.spares {
            let side = if left { Side::Left } else { Side::Right };
            if self.crutches.as_ref().is_none_or(|c| c.left != left) {
                let long = self.mover.on_crutches(&self.body.person, Some(side), GRIP);
                self.crutches = long.and_then(|l| Pair::new(&self.body.person, left, l));
                if busy {
                    self.mover.on_crutches(&self.body.person, None, 0.0);
                }
            }
            if !busy {
                self.mover.on_crutches(&self.body.person, Some(side), GRIP);
            }
        } else {
            self.crutches = None;
        }
        if busy {
            // What they use stands on a flat floor.
            self.mover.follow(a.pos.to_array(), a.yaw, a.velocity.to_array(), dt);
        } else {
            // GUESS: everybody has some of their mind elsewhere, one
            // a tenth and another half of it.
            let own = (i as f32 * 0.618_034).fract();
            // The study's people who fell were over 65. GUESS: the strength to
            // save oneself fades from 45 to 80.
            let age = stands.cast.get(w.who).life.as_ref().map_or(30.0, |l| l.age);
            let tired = ((age - 45.0) / 35.0).clamp(0.0, 1.0);
            let wits = Wits { attention: 0.9 - 0.4 * own, tired };
            self.mover.may_fall(true);
            let ground = |p: [f32; 3]| world.ground_below(p.into());
            self.mover.carries_mood(mood.all());
            self.mover.aches(w.aches);
            if let Some(s) = self.mover.follow_on(a.pos.to_array(), a.yaw, a.velocity.to_array(), dt, wits, &ground) {
                self.body.caught(s.strength, s.toward(a.pos, a.yaw, a.velocity, 1.6));
            }
        }
        if let Some(c) = &mut self.crutches {
            // Beside where they sit: where they stood up from if that is at the side, or else next to their feet.
            let side = w.errand.filter(|e| e.at_it.is_some()).map_or(0.42, |e| {
                let x = (Quat::from_rotation_y(-a.yaw) * (e.spot.enter - e.spot.at)).x;
                if x.abs() > 0.3 { 0.10 * x.signum() } else { 0.42 }
            });
            let place = (a.pos + Quat::from_rotation_y(a.yaw) * Vec3::new(side, 0.0, 0.0), a.yaw);
            c.step(self.mover.crutches(), place, dt);
        }
        // From here on over a floor at the walker's own height.
        let floor = if self.mover.on_ground() { a.pos.y } else { 0.0 };
        if let (true, Some(l)) = (seen && (!busy || using_thing), made) {
            *lod = Some(l);
        }
        if let (false, Some(l)) = (fresh, &*lod) {
            return l.draws_at(a.pos, a.yaw);
        }
        // The skin and clothes of who stands, walks, or uses a thing wait for the next picture.
        let aside_walk = aside && seen && !busy;
        let can_aside_thing = aside && seen && using_thing && !in_game && dance.is_none() && meeting.is_none() && self.hands.is_some() && lod.is_some();
        self.body.from = d;
        // From further off nobody sees a blink.
        let close = d < if self.body.says.is_some() { 30.0 } else { 15.0 };
        self.body.seen_from(d);
        if close {
            self.body.feels = mood.over(self.mover.feels());
        }
        let sticks: Vec<DynDraw> = self.crutches.iter().flat_map(Pair::draws).collect();
        let mut pending_hand = None;
        if can_aside_thing {
            if let (Some(Errand { spot, at_it: Some((since, long)) }), Some(hands), Some(l)) = (w.errand, &mut self.hands, &*lod) {
                // (abed, or there before their body was)
                if !hands.is_at(&spot, w.sling) {
                    hands.start(stands, &spot, w.sling, if w.bed.is_some() { 7200.0 } else { long });
                }
                if let Some(plan) = hands.prepare(stands, &spot, since, close) {
                    if plan.share >= 1.0 {
                        let draws = l.draws_at(a.pos, a.yaw);
                        let into = self.fresh.clone();
                        self.body.send_ahead(move |b| {
                            let Some((mut draws, _)) = plan.finish(b, t, None) else { return };
                            draws.extend(sticks);
                            *into.lock().unwrap_or_else(PoisonError::into_inner) = Some(Lod { draws, textured: Vec::new(), at: (a.pos, a.yaw) });
                        });
                        return draws;
                    }
                    pending_hand = Some(plan);
                }
            }
        }
        if close {
            if !aside_walk {
                self.body.live(&FaceMuscles::default(), t);
            }
            self.mover.hold_head(self.body.nod);
        } else {
            self.mover.hold_head(Quat::IDENTITY);
        }
        // The pose is in the world; keep the mesh near its own origin.
        let mut pose = self.mover.pose(0.0);
        pose.root_translation[0] -= a.pos.x;
        pose.root_translation[1] -= floor;
        pose.root_translation[2] -= a.pos.z;
        let (skull, turn) = self.mover.skull();
        let skull = skull - Vec3::Y * floor;
        let (skull, here) = (skull - Vec3::new(a.pos.x, 0.0, a.pos.z), Mat4::from_translation(a.pos));
        if let (true, Some(l)) = (aside_walk, &*lod) {
            let draws = l.draws_at(a.pos, a.yaw);
            let into = self.fresh.clone();
            self.body.send_ahead(move |b| {
                if close {
                    b.live(&FaceMuscles::default(), t);
                }
                let Some(mut laid) = b.lay(&pose, skull, turn) else { return };
                if close {
                    b.swing_cheeks(&mut laid.skin, laid.skull, laid.turn, here, t);
                }
                let mut draws = b.wears(laid, t, here);
                draws.extend(sticks);
                *into.lock().unwrap_or_else(PoisonError::into_inner) = Some(Lod { draws, textured: Vec::new(), at: (a.pos, a.yaw) });
            });
            return draws;
        }
        let Some(mut laid) = self.body.lay(&pose, skull, turn) else { return Vec::new() };
        let mut draws = if let (Some(Game { at_it: Some(_) }), Some(ball)) = (w.game, &mut self.ball) {
            ball.draws(&mut self.body, t, &laid.moved(here), close)
        } else if let (Some((c, k)), Some(partner)) = (dance, &mut self.partner) {
            c.draws(k, partner, &mut self.body, stands.clock, t, &laid.moved(here), close)
        } else if let (Some((m, k)), Some(partner)) = (meeting, &mut self.partner) {
            m.draws(k, partner, &mut self.body, stands.clock, t, &laid.moved(here), close)
        } else if let Some(plan) = pending_hand {
            plan.finish(&mut self.body, t, Some(&laid.moved(here))).map(|(d, _)| d).unwrap_or_default()
        } else if let (Some(Errand { spot, at_it: Some((since, long)) }), Some(hands)) = (w.errand, &mut self.hands) {
            // (abed, or there before their body was)
            if !hands.is_at(&spot, w.sling) {
                hands.start(stands, &spot, w.sling, if w.bed.is_some() { 7200.0 } else { long });
            }
            hands.draws(&mut self.body, stands, &spot, since, t, &laid.moved(here), close)
        } else {
            if close {
                self.body.swing_cheeks(&mut laid.skin, laid.skull, laid.turn, here, t);
            }
            self.body.wears(laid, t, here)
        };
        draws.extend(sticks);
        *lod = Some(Lod { draws: draws.clone(), textured: Vec::new(), at: (a.pos, a.yaw) });
        draws
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3Swizzles;
    use crate::play::dancers;
    use foreplay_eris::living::land::PlaceKind;
    use foreplay_eris::living::life::Act;
    use foreplay_eris::living::wounds::{Blow, How, Site};
    use crate::play::world::{test_layout, IslandWorld};

    #[test]
    fn persona_start_retires_the_ordinary_crowd_worker() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut crowd = Crowd::new(lay, &world, true);
        assert!(crowd.rx.is_some());
        let walkers = crowd.positions();
        crowd.use_persona_people(7);
        assert!(crowd.rx.is_none());
        assert!(crowd.persona_people());
        assert_eq!(crowd.positions(), walkers);
        assert_eq!(crowd.people.len(), crowd.walkers.len());
    }

    #[test]
    fn walkers_walk_the_town_and_stay_on_the_ground() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        let start = c.positions();
        for _ in 0..(120 * 40) {
            c.step(1.0 / 120.0, &world, &[]);
        }
        let moved = c.walkers.iter().zip(&start).filter(|(w, s)| w.pos.distance(**s) > 8.0).count();
        assert!(moved >= CROWD / 2, "{moved} of {CROWD} walked somewhere");
        for w in &c.walkers {
            // decks and piers count: the nav stand height is the walkable floor
            let g = c.nav.stand_height(&world, Vec2::new(w.pos.x, w.pos.z));
            assert!((w.pos.y - g).abs() < 0.7, "walker floating / sunk: {} vs {g}", w.pos.y);
            assert!(w.pos.y > -0.5, "walker in the sea at {:?}", w.pos);
        }
    }

    /// The player says hello: they stop, turn to the player and talk, heard from where they are;
    /// then they walk on.
    #[test]
    fn a_passer_by_talks_to_the_player() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        let dt = 1.0 / 120.0;
        for _ in 0..600 {
            c.step(dt, &world, &[]);
        }
        let beside = |c: &Crowd, i: usize| c.walkers[i].pos + Vec3::new(1.0, 0.0, 0.3);
        assert!((0..CROWD).all(|i| c.talker(beside(&c, i)).is_none()), "nobody has anything to say");
        let dir = crate::play::voices::tests::folder("crowd");
        c.lines = Lines::read(&dir);
        std::fs::remove_dir_all(dir).unwrap();
        let i = (0..CROWD).find(|i| c.walkers[*i].speed > 0.5 && c.talker(beside(&c, *i)) == Some(*i)).expect("somebody walks by");
        let beside = beside(&c, i);
        c.player = Some(beside);
        c.greets(i);
        let (at, mut mix, mut block) = (c.walkers[i].pos, IslandSoundscape::new(48_000.0), [[0.0f32; 2]; 400]);
        mix.set_listener(beside + Vec3::Y * 1.6, Vec3::NEG_Z, Vec3::ZERO);
        let mut jaws = Vec::new();
        for _ in 0..90 {
            c.step(dt, &world, &[]);
            c.sounds(&mut mix);
            mix.render(&mut block);
            jaws.push(c.voices[i].face(c.stands.clock).unwrap().face.values[57]);
        }
        assert!(mix.voices() == 1 && c.walkers[i].pos == at);
        assert!(jaws.iter().fold(0.0f32, |a, b| a.max(*b)) > jaws[5] + 0.05, "the mouth opens on the vowel: {jaws:?}");
        let to = beside - at;
        assert!(wrap_pi(to.x.atan2(to.z) - c.walkers[i].yaw).abs() < 0.9, "turned to the player");
        assert_ne!(c.talker(beside), Some(i), "one thing at a time");
        for _ in 0..(120 * 12) {
            c.step(dt, &world, &[]);
        }
        assert!(!c.voices[i].talks() && c.walkers[i].pos.distance(at) > 1.0, "walks on");
    }

    /// Half an hour in town: the bar, the fountain and the ashtray all get
    /// their guests, one to a spot, and nobody jumps on the way.
    #[test]
    fn walkers_use_what_is_around() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        c.hour = 20.0;
        let names: Vec<String> = c.stands.stands.iter().map(|s| s.knack.id.clone()).collect();
        assert_eq!(&names[..3], ["bar", "drinking fountain", "smoke break"]);
        assert!(names.iter().any(|n| n == "bench"), "plaza benches registered: {names:?}");
        assert!(names.iter().any(|n| n == "cafe table"), "plaza cafe tables registered: {names:?}");
        let (mut used, mut games) = (vec![0usize; c.stands.stands.len()], 0);
        let mut walked = 0.0;
        for _ in 0..(30 * 60 * 30) {
            let was = c.positions();
            let before = c.taken();
            let players = |c: &Crowd| c.walkers.iter().filter(|w| w.game.is_some_and(|g| g.at_it.is_some())).count();
            let played = players(&c);
            c.step(1.0 / 30.0, &world, &[]);
            let now = c.taken();
            assert!(players(&c) < 2, "two with one ball");
            games += usize::from(players(&c) > played);
            for (k, s) in now.iter().enumerate() {
                assert!(!now[..k].contains(s), "two at one spot");
                if !before.contains(s) {
                    used[s.stand] += 1;
                }
            }
            for (a, w) in was.iter().zip(&c.walkers) {
                let d = a.xz().distance(w.pos.xz());
                assert!(d < 0.09, "{d} m in a step");
                walked += d;
            }
        }
        println!("{used:?} uses, {games} games, {:.0} m walked each", walked / CROWD as f32);
        assert!(used[..3].iter().all(|u| *u > 1) && games > 1, "{used:?} {games}");
        assert!(walked / CROWD as f32 > 400.0, "they still walk about: {walked}");
    }

    #[test]
    fn social_duo_kind_covers_all_variants() {
        let cases = [
            (Social::Wave, DuoKind::Wave),
            (Social::Handshake, DuoKind::Handshake),
            (Social::Hug, DuoKind::Hug),
            (Social::HoldHands, DuoKind::HoldHands),
            (Social::Talk, DuoKind::Talk),
            (Social::Argue, DuoKind::Argue),
        ];
        for (social, expected) in cases {
            assert_eq!(social_duo_kind(social), expected);
        }
    }

    #[test]
    fn deed_meet_drives_duo_and_cancels_immediately_on_end() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        // Place two walkers face-to-face on clear open plaza ground (away from the central fountain).
        let (plaza, _) = c.places.resolve(Place::Plaza(0.0, 0.0));
        let (p0, p1) = (0..24)
            .find_map(|k| {
                let a = k as f32 * std::f32::consts::TAU / 24.0;
                let mid = plaza + Vec2::from_angle(a) * 7.5;
                let side = Vec2::from_angle(a + std::f32::consts::FRAC_PI_2) * 0.9;
                let (q0, q1) = (mid - side, mid + side);
                let ok = [q0, mid, q1].into_iter().all(|q| {
                    let y = c.nav.stand_height(&world, q);
                    !world.blocked(Vec3::new(q.x, y, q.y), 0.35)
                });
                ok.then_some((q0, q1))
            })
            .expect("open spot on plaza for duo meeting");
        c.walkers[0].pos = Vec3::new(p0.x, c.nav.stand_height(&world, p0), p0.y);
        c.walkers[1].pos = Vec3::new(p1.x, c.nav.stand_height(&world, p1), p1.y);
        // Zero needs so Eris keeps the explicit Deed::Meet uninterrupted until we trigger threat.
        let (w0, w1) = (c.walkers[0].who, c.walkers[1].who);
        for who in [w0, w1] {
            if let Some(life) = c.stands.cast.get_mut(who).life.as_mut() {
                life.needs.fill(0.0);
            }
        }
        c.stands.cast.get_mut(w0).at = c.walkers[0].pos;
        c.stands.cast.get_mut(w1).at = c.walkers[1].pos;
        assert!(c.stands.cast.pair_meet(w0, w1, Social::Handshake, 8.0));

        let mut became_active = false;
        for _ in 0..300 {
            c.step(1.0 / 60.0, &world, &[]);
            if c.meetings.iter().any(|m| m.who == [0, 1] && m.active()) {
                became_active = true;
                break;
            }
        }
        assert!(became_active, "paired Deed::Meet should activate Duo meeting");

        // Trigger threat/damage to end Deed::Meet immediately and verify instant cancellation.
        c.stands.cast.get_mut(w0).health = 0.6;
        c.step(1.0 / 60.0, &world, &[]);
        assert!(c.meetings.iter().all(|m| m.who != [0, 1]), "meeting must cancel immediately when Deed::Meet ends");
    }

    #[test]
    fn plaza_benches_are_usable_by_player_without_live_here() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        let bench_idx = c.stands.stands.iter().position(|s| s.knack.id == "bench").expect("plaza bench registered");
        let spot_enter = c.stands.stands[bench_idx].spot(bench_idx, 0).enter;
        let taken = c.spot_for_player(spot_enter, 1.5).expect("player can sit on plaza bench");
        assert_eq!(taken.stand, bench_idx);
        c.stands.left(&taken);

        // Calling live_here must reuse the existing plaza benches instead of duplicating them.
        let benches_before = c.stands.stands.iter().filter(|s| s.knack.id == "bench").count();
        c.live_here(lay, &world);
        let benches_after = c.stands.stands.iter().filter(|s| s.knack.id == "bench").count();
        assert_eq!(benches_before, benches_after, "live_here should deduplicate plaza benches");
    }

    /// Somebody of the living town who is only on the way to a table leaves it to the player.
    #[test]
    fn who_is_still_coming_leaves_the_table_to_the_player() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        c.hour = 6.0;
        c.live_here(lay, &world);
        let dt = 1.0 / 30.0;
        for step in 0..(1500 * 30) {
            c.hour = (6.0 + step as f32 * dt / 150.0) % 24.0;
            c.step(dt, &world, &[]);
            let coming = c.walkers.iter().find_map(|w| {
                let e = w.errand.filter(|e| e.at_it.is_none() && w.aim == Some(Aim::At(e.spot)) && w.pos.distance(e.spot.enter) > 3.0)?;
                (c.stands.stands[e.spot.stand].knack.id == "bench").then_some(e.spot)
            });
            let Some(s) = coming else { continue };
            assert!(c.stands.taken_by_player(s.enter, 0.3).is_none(), "it is spoken for");
            assert!(c.spot_for_player(s.enter, 0.3).is_some());
            return;
        }
        panic!("nobody went to a bench");
    }

    /// Whoever sleeps till the evening finds the town where its day has got to: they come out of
    /// their doors, sit down where they want to, and are at home by night.
    #[test]
    fn a_jump_of_the_clock_leaves_everybody_in_their_day() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        c.hour = 9.0;
        c.live_here(lay, &world);
        let dt = 1.0 / 20.0;
        let mut out = Vec::new();
        for hour in [9.0, 12.2, 19.0, 3.0] {
            c.hour = hour;
            let (mut most, mut at_it) = (0, 0);
            for step in 0..(90 * 20) {
                c.hour = hour + step as f32 * dt / 150.0;
                c.step(dt, &world, &[]);
                most = most.max(c.walkers.iter().filter(|w| w.inside.is_none()).count());
                at_it = at_it.max(c.walkers.iter().filter(|w| w.errand.is_some_and(|e| e.at_it.is_some())).count());
            }
            let now = c.walkers.iter().filter(|w| w.inside.is_none()).count();
            println!("{hour:4.1}: at most {most} out, {at_it} at a thing; {now} out after 90 seconds");
            out.push((most, at_it, now));
        }
        // Somebody who was playing leaves the court to others.
        c.walkers[0].game = Some(Game { at_it: Some((0.0, 40.0)) });
        c.stands.court.as_mut().expect("the island has a court").busy = true;
        c.later(&world);
        assert!(c.walkers[0].game.is_none() && !c.stands.court.as_ref().unwrap().busy, "the court stays taken");
        assert!(out[1].1 >= 1, "nobody is out at noon: {out:?}");
        assert!(out[2].0 >= 3, "nobody is out in the evening: {out:?}");
        assert!(out[3].2 <= 1, "they are up at night: {out:?}");
    }

    /// Somebody is beaten badly: they walk to the clinic, are brought to the hospital, lie in one of its
    /// beds, get well there and go back to their life.
    #[test]
    fn the_hurt_lie_in_the_hospital_until_they_are_well() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let clinic = lay.clinic.as_ref().expect("the island has a hospital");
        let mut c = Crowd::new(lay, &world, false);
        c.hour = 11.0;
        c.live_here(lay, &world);
        assert_eq!(c.beds.len(), 6);
        let l = c.lives.as_mut().unwrap();
        let (a, b) = (l.who[2], l.who[3]);
        l.world.attacks(a, b);
        // Down on the pavement, the arm broken: that needs a bed for a day.
        let fall = Blow { how: How::Fall, spot: Some(Site::Shoulder), hard: 0.55 };
        l.fought(2, 3, [0.05, 0.62], &[(3, fall)]);
        let name = l.world.name(b).to_string();
        let (mut slept, mut left) = (None, None);
        let dt = 1.0 / 20.0;
        // Two days at most.
        for step in 0..(2 * 3600 * 20) {
            c.hour = (11.0 + step as f32 * dt / 150.0) % 24.0;
            c.step(dt, &world, &[]);
            let t = step as f32 * dt / 150.0;
            let health = c.lives.as_ref().unwrap().world.beings[b as usize].health;
            match (slept, c.walkers[3].bed) {
                (None, Some((spot, _))) => {
                    println!("{name} is in bed after {t:.1} hours, health {health:.2}, {}", c.walkers[3].doing());
                    let p = clinic.within(spot.at.xz());
                    assert!(p.x.abs() < 9.0 && (-13.0..0.0).contains(&p.y), "a bed at {p}");
                    assert!(world.blocked(spot.at.with_y(spot.at.y + 0.2), 0.05), "no bed there");
                    slept = Some(t);
                }
                (Some(_), None) => {
                    println!("{name} leaves after {t:.1} hours, health {health:.2}");
                    let ails = c.lives.as_ref().unwrap().world.ails(b);
                    println!("{ails:?}");
                    // Set, and still weeks from healed.
                    assert!(health > 0.6 && ails[0].contains("at the clinic") && ails[0].contains("more days"), "{health}");
                    left = Some(t);
                    break;
                }
                _ => {}
            }
        }
        assert!(slept.is_some() && left.is_some(), "in bed after {slept:?}, out after {left:?} hours");
        let was = c.walkers[3].inside;
        println!("then: {}, {was:?}", c.lives.as_ref().unwrap().world.thinking(b));
    }

    /// A slow car pushes, a quick one throws them over and breaks something, and whoever cannot
    /// get up lies there until they are fetched. Nobody sinks, flies off or vanishes while the
    /// player looks.
    #[test]
    fn a_car_hits_somebody_in_the_street() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let (mut rose, mut lay_there, mut wide) = (0, 0, Vec::new());
        for (round, speed) in [3.0f32, 6.0, 8.0, 11.0, 14.0, 20.0, 25.0].into_iter().enumerate() {
            let mut c = Crowd::new(lay, &world, false);
            c.hour = 11.0;
            c.live_here(lay, &world);
            let dt = 1.0 / 60.0;
            let mut step = |c: &mut Crowd| {
                c.hour = (c.hour + dt / 150.0) % 24.0;
                c.step(dt, &world, &[]);
            };
            let mut who = None;
            for _ in 0..(400 * 60) {
                step(&mut c);
                who = c.on_foot().find(|w| w.2.length() > 0.8);
                if who.is_some() {
                    break;
                }
            }
            let (i, at, v, yaw) = who.expect("somebody walks in the street");
            c.eye = at + Vec3::new(4.0, 2.0, 0.0);
            let rel = Quat::from_rotation_y(round as f32) * Vec3::Z * speed;
            c.run_over(i, Hit::vehicle(at, yaw, at + Vec3::Y * 0.5 - rel * 0.02, rel - v, 1_400.0), speed);
            assert!(c.is_down(i));
            let (mut far, mut stood) = (0.0f32, None);
            for s in 0..(20 * 60) {
                step(&mut c);
                let w = &c.walkers[i];
                if stood.is_none() {
                    far = far.max(w.pos.distance(at));
                }
                assert!(w.pos.is_finite() && w.inside.is_none(), "gone while somebody looks");
                assert!(w.pos.y > world.ground_below(w.pos + Vec3::Y) - 0.4, "sank into the ground");
                if !c.is_down(i) && stood.is_none() {
                    stood = Some(s as f32 * dt);
                }
            }
            let l = c.lives.as_ref().unwrap();
            let (id, town) = (l.who[i], &l.world);
            println!("{speed} m/s: thrown {far:.1} m, up after {stood:?} s, alive {}, {:?}", town.beings[id as usize].alive, town.ails(id));
            if far > 1.0 + 0.12 * speed * speed {
                wide.push(format!("{far:.1} m at {speed} m/s"));
            }
            match stood {
                Some(_) => rose += 1,
                None => {
                    lay_there += 1;
                    assert!(!town.can_stand(id) || !town.beings[id as usize].alive || !town.who(id).injuries.is_empty());
                    // Nobody looks any more.
                    c.eye = Vec3::splat(5_000.0);
                    let mut fetched = false;
                    for _ in 0..(600 * 60) {
                        step(&mut c);
                        fetched |= c.walkers[i].inside.is_some();
                        if fetched {
                            break;
                        }
                    }
                    assert!(fetched && !c.is_down(i), "nobody came");
                }
            }
        }
        // As people hit by cars are thrown: about 0.09 times the speed squared.
        assert!(wide.is_empty(), "{wide:?}");
        assert!(rose >= 2 && lay_there >= 1, "{rose} got up, {lay_there} did not");
    }

    /// Two of the living town come to blows: they go to an open spot, fight it out there without
    /// a jump or a wall in the way, one goes down and gets up, and both go on with their day, the
    /// worse for it.
    #[test]
    fn two_fight_it_out_in_the_open() {
        // With the pots, lamps and trees of the real game in the way (Fernbank, matching test_layout).
        let scene = crate::scene::Scene::build_level("fernbank-island");
        let lay = &scene.layout;
        IslandWorld::register_props(lay, &scene.content.instanced);
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        c.hour = 11.0;
        c.live_here(lay, &world);
        let rings = c.lives.as_ref().unwrap().room_for_fights();
        println!("room for {rings} fights at once");
        assert!(rings >= 3);
        let (dt, mut fights) = (1.0 / 60.0, 0);
        for round in 0..3 {
            // Somewhere out of their homes, and grown up.
            let mut two = None;
            for _ in 0..(400 * 60) {
                c.hour = (c.hour + dt / 150.0) % 24.0;
                c.step(dt, &world, &[]);
                let l = c.lives.as_ref().unwrap();
                let out = |i: &usize| {
                    let (act, place, mode) = l.doing(*i);
                    mode.is_none() && act != Act::Sleep && act != Act::Heal && l.world.kind(place) != PlaceKind::Home && l.world.beings[l.who[*i] as usize].health > 0.7
                };
                let all: Vec<usize> = (0..CROWD).filter(out).collect();
                if all.len() > 1 {
                    two = Some([all[round % all.len()], all[(round + 1) % all.len()]]);
                    break;
                }
            }
            let two = two.expect("they go out");
            let health = |c: &Crowd| two.map(|i| c.lives.as_ref().unwrap().world.beings[c.lives.as_ref().unwrap().who[i] as usize].health);
            let l = c.lives.as_mut().unwrap();
            let names = two.map(|i| l.world.name(l.who[i]).to_string());
            let (a, b) = (l.who[two[0]], l.who[two[1]]);
            l.world.attacks(a, b);
            assert_eq!(l.brawls(), [two]);
            let was = health(&c);
            let (mut began, mut down, mut walls, mut told, mut over) = (None, false, 0.0, None, None);
            let mut watcher = None;
            let start = c.hour;
            for step in 0..(240 * 60) {
                c.hour = (start + step as f32 * dt / 150.0) % 24.0;
                let before = two.map(|i| (c.walkers[i].pos, c.walkers[i].inside));
                c.step(dt, &world, watcher.as_slice());
                // Somebody stands right where they were going to fight: they find another place.
                if let (None, true, [Some(Aim::Fights(a, _)), Some(Aim::Fights(b, _))]) = (watcher, round % 2 == 1, two.map(|i| c.walkers[i].aim)) {
                    let mid = (a + b) / 2.0;
                    watcher = Some((Vec3::new(mid.x, world.height(mid.x, mid.y), mid.y), 0.35));
                }
                if let (Some((at, _)), Some(f)) = (watcher, c.fights.first()) {
                    let near = [0, 1].map(|k| f.brawl.place(k).0.distance(at)).into_iter().fold(f32::MAX, f32::min);
                    assert!(near > 1.0, "they fight {near} m from somebody who stands there");
                }
                let t = step as f32 * dt;
                for (k, i) in two.into_iter().enumerate() {
                    let w = &c.walkers[i];
                    if (before[k].1, w.inside) == (None, None) && !c.fights.iter().any(|f| f.brawl.is_down(k)) {
                        let d = before[k].0.xz().distance(w.pos.xz());
                        assert!(d < 0.14, "{} jumps {d} m at {t:.1} s", names[k]);
                    }
                    if c.fighting(i) && world.blocked(w.pos, 0.05) {
                        walls += dt;
                    }
                }
                if let Some(f) = c.fights.first() {
                    if began.is_none() {
                        began = Some(t);
                        println!("{names:?} begin after {t:.1} s, {:?}", two.map(|i| c.lives.as_ref().unwrap().mettle(i)));
                    }
                    down |= f.brawl.is_down(0) || f.brawl.is_down(1);
                    if told.is_none() && let Some(o) = f.brawl.outcome() {
                        told = Some(o);
                        println!("{t:.1} s: {} wins after {:.1} s, blows that landed {:?}, {o:?}", names[o.won], f.brawl.time, f.brawl.landed);
                    }
                } else if began.is_some() {
                    over = Some(t);
                    break;
                }
            }
            let (o, over) = (told.expect("somebody wins"), over.expect("it ends"));
            println!("over at {over:.1} s, down {down}, {walls:.1} s in walls, health {was:?} to {:?}", health(&c));
            assert!(walls < 0.3, "{walls} s in walls");
            assert!(health(&c)[1 - o.won] < was[1 - o.won] - 0.1);
            fights += u32::from(down);
            let l = c.lives.as_ref().unwrap();
            assert!(l.brawls().is_empty());
            println!("then: {:?}", two.map(|i| l.world.thinking(l.who[i])));
            for _ in 0..(20 * 60) {
                c.hour = (c.hour + dt / 150.0) % 24.0;
                c.step(dt, &world, &[]);
            }
        }
        assert!(fights >= 2, "{fights} of 3 end with somebody down");
    }

    /// Music plays, two come and dance; it stops, and they part and go on
    /// with their day. A fright ends it at once.
    #[test]
    fn two_dance_while_there_is_music() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        let (plaza, _) = c.places.resolve(Place::Plaza(0.0, 0.35));
        let style = foreplay_motion::dance::Style::Waltz;
        let floor = Vec3::new(plaza.x, world.height(plaza.x, plaza.y), plaza.y);
        c.stands.band = None;
        c.stands.music = Some(dancers::Music { floor, radius: 3.0, beat: style.beat(), style });
        let dances = |c: &Crowd| c.couple.as_ref().is_some_and(Couple::dances);
        let steps = |c: &mut Crowd, secs: f32, until: &dyn Fn(&Crowd) -> bool| {
            for i in 0..(secs * 30.0) as usize {
                if until(c) {
                    return Some(i as f32 / 30.0);
                }
                let was = c.positions();
                c.step(1.0 / 30.0, &world, &[]);
                for (a, w) in was.iter().zip(&c.walkers) {
                    assert!(a.xz().distance(w.pos.xz()) < 0.09, "somebody jumps");
                }
            }
            None
        };
        let came = steps(&mut c, 240.0, &dances).expect("nobody dances");
        let two = c.couple.as_ref().unwrap().who;
        println!("walkers {two:?} dance after {came:.0} s");
        assert!(two.iter().all(|i| c.walkers[*i].body.now() == Move::Dance));
        steps(&mut c, 5.0, &|_| false);
        assert!(dances(&c));
        c.stands.music = None;
        let over = steps(&mut c, 30.0, &|c| !dances(c)).expect("they never stop");
        assert!(over > 1.0, "dropped each other after {over} s");
        assert!(two.iter().all(|i| c.walkers[*i].body.now() == Move::Walk));
        let from = two.map(|i| c.walkers[i].pos);
        steps(&mut c, 40.0, &|_| false);
        assert!(two.iter().zip(from).any(|(i, p)| c.walkers[*i].pos.distance(p) > 3.0), "stuck there");
    }

    /// The band on the plaza has dancers for a good part of its playing.
    #[test]
    fn people_dance_to_the_band() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        c.hour = 15.0;
        let (mut music, mut danced, mut first) = (0.0f32, 0.0f32, None);
        for i in 0..(8 * 60 * 30) {
            c.step(1.0 / 30.0, &world, &[]);
            let on = c.couple.as_ref().is_some_and(Couple::dances);
            music += f32::from(u8::from(c.stands.music.is_some())) / 30.0;
            danced += f32::from(u8::from(on)) / 30.0;
            if on && first.is_none() {
                first = Some(i as f32 / 30.0);
            }
        }
        println!("the first dance after {first:?} s, {danced:.0} s of dancing in {music:.0} s of music");
        assert!(danced > 0.4 * music, "{danced} s of {music}");
    }

    /// Whatever they are at, a fright gets them out of it.
    #[test]
    fn a_fright_ends_what_they_are_at() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        c.hour = 20.0;
        let mut seen = [false; 2];
        for _ in 0..(30 * 60 * 30) {
            c.step(1.0 / 30.0, &world, &[]);
            let Some(i) = c.walkers.iter().position(|w| match w.body.now() {
                Move::Use => !seen[0],
                Move::Play => !seen[1],
                _ => false,
            }) else { continue };
            seen[usize::from(c.walkers[i].body.now() == Move::Play)] = true;
            // Somebody bumps into them, hard.
            let who = c.walkers[i].who;
            c.stands.cast.get_mut(who).health -= 0.2;
            let busy = |c: &Crowd| c.walkers[i].errand.is_some_and(|e| e.at_it.is_some()) || c.walkers[i].game.is_some_and(|g| g.at_it.is_some());
            assert!(busy(&c));
            let long = (0..300).take_while(|_| {
                c.step(1.0 / 30.0, &world, &[]);
                busy(&c)
            });
            assert!(long.count() < 60, "still at it");
        }
        assert_eq!(seen, [true; 2], "nobody at the bar or the ball");
    }

    /// Whoever has only set off for the ashtray leaves it to the player beside
    /// it; whoever smokes there does not.
    #[test]
    fn the_player_comes_first_when_nobody_is_there_yet() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        let smoke = c.stands.stands.iter().position(|s| s.knack.id == "smoke break").unwrap();
        let at = c.stands.stands[smoke].spot(smoke, 0).enter;
        let (mut on_the_way, mut there) = (0, 0);
        for _ in 0..(20 * 60 * 30) {
            c.step(1.0 / 30.0, &world, &[]);
            let w = c.walkers.iter().position(|w| w.errand.is_some_and(|e| e.spot.stand == smoke));
            let Some(i) = w else { continue };
            let sits = c.walkers[i].errand.is_some_and(|e| e.at_it.is_some());
            let far = c.walkers[i].pos.distance(at);
            if sits && there < 3 {
                assert!(c.spot_for_player(at, 2.0).is_none(), "two at one spot");
                there += 1;
            } else if !sits && far > 3.0 && on_the_way < 3 && there > 0 {
                let spot = c.spot_for_player(at, 2.0).expect("nobody is there yet");
                for _ in 0..300 {
                    c.step(1.0 / 30.0, &world, &[]);
                    assert!(c.walkers.iter().all(|w| w.errand.is_none_or(|e| e.spot != spot)), "still comes");
                }
                c.stands.left(&spot);
                on_the_way += 1;
            }
        }
        assert!(on_the_way > 0 && there > 0, "{on_the_way} {there}");
    }

    #[test]
    fn persona_people_walk_with_bodies() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        c.use_persona_people(7);
        // wait for the worker
        let rx = c.people_rx.take().unwrap();
        // Everybody's body comes before anybody's clothes.
        while c.people.iter().filter(|p| p.is_some()).count() < CROWD {
            match rx.recv().unwrap() {
                (i, Comes::Body(p)) => c.people[i] = Some(*p),
                (_, Comes::Moves(_) | Comes::Hair(_)) => {}
                (_, Comes::Clothes(_)) => panic!("clothes first"),
            }
        }
        for _ in 0..240 {
            c.step(1.0 / 120.0, &world, &[]);
        }
        let eye = c.walkers[0].pos + Vec3::new(0.0, 1.6, 4.0);
        let (d0, _) = c.draws(eye, &world, 1.0);
        let (d1, _) = c.draws(eye, &world, 1.1);
        assert!(!d0.is_empty() && !d1.is_empty());
        assert!(d1.iter().filter(|d| d.mesh.vertices.len() > 18_000).count() >= d1.len() / 3);
        for d in &d1 {
            assert!(d.mesh.vertices.iter().all(|v| v.pos.iter().all(|x| x.is_finite())));
        }
        // Somebody who sat down before their body was there is seen all the same.
        let spot = (0..c.stands.stands.len()).find_map(|k| c.spot_for_player(c.stands.stands[k].at, 4.0)).expect("a free place");
        for w in &mut c.walkers[1..] {
            w.pos.x += 1000.0;
        }
        let w = &mut c.walkers[0];
        (w.pos, w.yaw, w.inside, w.game) = (spot.at, spot.yaw, None, None);
        w.errand = Some(Errand { spot, at_it: Some((20.0, 60.0)) });
        let (d2, _) = c.draws(spot.at + Vec3::new(0.0, 1.6, 4.0), &world, 5.0);
        assert!(!d2.is_empty(), "nobody sits there");
    }

    #[test]
    fn meeting_cancel_and_timeout_end_cast_deed_without_recreating() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        let a = 0;
        let b = 1;
        let wa = c.walkers[a].who;
        let wb = c.walkers[b].who;
        let (plaza, _) = c.places.resolve(Place::Plaza(0.0, 0.0));
        let (p0, p1) = (0..24)
            .find_map(|k| {
                let ang = k as f32 * std::f32::consts::TAU / 24.0;
                let mid = plaza + Vec2::from_angle(ang) * 7.5;
                let side = Vec2::from_angle(ang + std::f32::consts::FRAC_PI_2) * 0.9;
                let (q0, q1) = (mid - side, mid + side);
                let ok = [q0, mid, q1].into_iter().all(|q| {
                    let y = c.nav.stand_height(&world, q);
                    !world.blocked(Vec3::new(q.x, y, q.y), 0.35)
                });
                ok.then_some((q0, q1))
            })
            .expect("open spot on plaza for timeout/cancel test");
        c.walkers[a].pos = Vec3::new(p0.x, c.nav.stand_height(&world, p0), p0.y);
        c.walkers[b].pos = Vec3::new(p1.x, c.nav.stand_height(&world, p1), p1.y);
        c.stands.cast.get_mut(wa).at = c.walkers[a].pos;
        c.stands.cast.get_mut(wb).at = c.walkers[b].pos;
        assert!(c.stands.cast.pair_meet(wa, wb, Social::Handshake, 10.0));
        c.meetings_on(&world);
        assert_eq!(c.meetings.len(), 1, "meeting created");

        // Approach timeout must end Deed::Meet in Cast and NOT recreate in same frame.
        c.meetings[0].since = 25.0;
        c.meetings_on(&world);
        assert!(c.meetings.is_empty(), "timed-out meeting must not recreate same frame");
        assert!(!matches!(c.stands.cast.order(wa).deed, Deed::Meet(_, _)));
        assert!(!matches!(c.stands.cast.order(wb).deed, Deed::Meet(_, _)));

        // Canceling one walker (e.g. run_over / fight) clears Cast Deed::Meet for BOTH partners.
        assert!(c.stands.cast.pair_meet(wa, wb, Social::Talk, 10.0));
        c.meetings_on(&world);
        assert_eq!(c.meetings.len(), 1);
        c.cancel_meeting(a);
        assert!(c.meetings.is_empty());
        assert!(!matches!(c.stands.cast.order(wa).deed, Deed::Meet(_, _)));
        assert!(!matches!(c.stands.cast.order(wb).deed, Deed::Meet(_, _)));
    }

    #[test]
    fn sung_and_shouting_voices_use_extended_effort_reach() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        let dir = crate::play::voices::tests::folder("effort");
        c.lines = Lines::read(&dir);
        std::fs::remove_dir_all(dir).unwrap();

        let render_at_60m = |c: &mut Crowd, idx: usize| -> f32 {
            let mut mix = IslandSoundscape::new(48_000.0);
            let pos = c.walkers[idx].pos;
            mix.set_listener(pos + Vec3::new(60.0, 1.6, 0.0), Vec3::NEG_X, Vec3::ZERO);
            let mut block = [[0.0f32; 2]; 400];
            let mut peak = 0.0f32;
            for _ in 0..16 {
                c.stands.clock += 400.0 / 48_000.0;
                c.sounds(&mut mix);
                mix.render(&mut block);
                for [l, r] in block {
                    peak = peak.max(l.abs()).max(r.abs());
                }
            }
            peak
        };

        // Conversational line ("hello") is silent at 60 m (range 45 m).
        let said = c.lines.named("hello", 1).unwrap();
        assert!(c.say(0, said, When::Now));
        assert_eq!(render_at_60m(&mut c, 0), 0.0, "conversational speech should be silent at 60 m");
        c.voices[0].hush();

        // Sung line ("la.sung.csv") automatically selects VoiceEffort::Sung (range 80 m).
        let sung = c.lines.named("la", 1).unwrap();
        assert!(c.say(0, sung, When::Now));
        assert!(render_at_60m(&mut c, 0) > 0.005, "sung line must carry at 60 m via VoiceEffort::Sung");
        c.voices[0].hush();

        // Pain cry uses VoiceEffort::Shouting (range 90 m).
        c.cry_pain(1, true);
        assert!(render_at_60m(&mut c, 1) > 0.005, "pain cry must carry at 60 m via VoiceEffort::Shouting");
    }

    #[test]
    fn walker_fall_transition_reports_eris_fall_with_cooldown() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        c.hour = 11.0;
        c.live_here(lay, &world);
        let i = 0;
        c.walkers[i].inside = None;
        c.walkers[i].speed = 1.3;
        let id = c.lives.as_ref().unwrap().who[i];
        let before = c.lives.as_ref().unwrap().world.who(id).injuries.len();

        // False -> true transition triggers exactly one Eris fall injury + pain cry.
        c.walkers[i].lies = Some((c.walkers[i].pos, c.walkers[i].yaw));
        c.step(1.0 / 60.0, &world, &[]);
        let after_first = c.lives.as_ref().unwrap().world.who(id).injuries.len();
        assert!(after_first > before, "fall transition must record an Eris How::Fall injury");
        assert!(c.voices[i].talks(), "falling walker should vocalize a pain cry");

        // Staying down or flickering within cooldown must not spam duplicate injuries.
        c.step(1.0 / 60.0, &world, &[]);
        c.walkers[i].lies = None;
        c.step(1.0 / 60.0, &world, &[]);
        c.walkers[i].lies = Some((c.walkers[i].pos, c.walkers[i].yaw));
        c.step(1.0 / 60.0, &world, &[]);
        assert_eq!(c.lives.as_ref().unwrap().world.who(id).injuries.len(), after_first, "fall cooldown must prevent duplicate fall injuries");
    }

    #[test]
    fn witness_reactions_turn_express_fear_and_rate_limit_help_cry() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        let (plaza, _) = c.places.resolve(Place::Plaza(0.0, 0.0));
        let y = c.nav.stand_height(&world, plaza);
        let incident = Vec3::new(plaza.x, y, plaza.y);
        // Place victim at 0, two witnesses nearby (1 at 4 m, 2 at 9 m), and one far away (3 at 35 m).
        c.walkers[0].pos = incident;
        c.walkers[1].pos = incident + Vec3::new(4.0, 0.0, 0.0);
        c.walkers[1].yaw = 0.0; // facing away from incident (-X)
        c.walkers[2].pos = incident + Vec3::new(0.0, 0.0, 9.0);
        c.walkers[2].yaw = 0.0;
        c.walkers[3].pos = incident + Vec3::new(35.0, 0.0, 0.0);
        for k in 0..4 {
            c.walkers[k].inside = None;
            c.walkers[k].bed = None;
            c.walkers[k].lies = None;
        }
        // Keep other walkers out of range for deterministic assertion.
        for k in 4..c.walkers.len() {
            c.walkers[k].pos = incident + Vec3::new(50.0, 0.0, 0.0);
        }

        let reacted = c.react_witnesses(incident, 0, true, c.stands.clock as f32);
        assert_eq!(reacted, 2, "only the 2 walkers within 18 m should react");
        assert!(c.voices[1].talks(), "nearest witness must cry for help");
        assert!(!c.voices[2].talks(), "rate limit prevents overlapping crowd help cries");
        assert!(!c.voices[3].talks(), "far walker outside 18 m should not react");
        let mood1 = c.stands.mood(c.walkers[1].who);
        assert!(mood1.surprised > 0.5 && mood1.afraid > 0.5, "witness must show surprise and fear: {mood1:?}");
        assert!(c.walkers[3].shock.is_none());

        // Stepping smoothly finishes turning the witness to face the incident.
        for _ in 0..40 {
            c.step(1.0 / 60.0, &world, &[]);
        }
        let to = incident - c.walkers[1].pos;
        let expected_yaw = to.x.atan2(to.z);
        assert!(wrap_pi(expected_yaw - c.walkers[1].yaw).abs() < 0.15, "witness must face incident");
    }

    #[test]
    fn busy_and_hospitalized_body_refreshes_harm_visuals() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let c = Crowd::new(lay, &world, false);
        let style = foreplay_people::MotionLibrary::own(&Style::default());
        let person = GamePerson::named_in(TOWN[0], FAR_HAIR, |o| wardrobe::painted(TOWN[0], o)).expect("named person");
        let mover = Mover::new(&style, &person.person, [0.0; 3], 0.0).expect("mover");
        let hands = Hands::new(&person, 5);
        let ball = Baller::new(&person.person, &style, 5);
        let partner = Partner::new(&person.person);
        let mut pb = PersonBody::new(person, mover, hands, ball, partner);

        // Hospitalized / busy walker (`errand.at_it = Some(...)` -> `busy == true`) with sling + mark + pallor.
        let spot = c.stands.stands[0].spot(0, 0);
        let mut w = c.walkers[0].clone();
        w.pos = spot.at;
        w.errand = Some(Errand { spot, at_it: Some((1.0, 60.0)) });
        w.bed = Some((spot, 1.0));
        w.pale = 0.8;
        w.sling = Some(true);
        w.marks = vec![Mark { site: Site::Eye, left: true, kind: super::super::marks::Kind::Bruise, bad: 0.7, days: 1.0, gone: 14.0 }];

        assert!(pb.body.sling.is_none(), "starts without sling");
        let mut lod = None;
        let _ = pb.draws(&w, 4.0, true, &mut lod, &Around { stands: &c.stands, world: &world, dance: None, meeting: None, aside: false }, 0, 1.0);
        assert!(pb.body.sling.is_some(), "busy/hospitalized walker must refresh sling visuals unconditionally");

        // Clearing sling on busy walker must also remove it.
        w.sling = None;
        let _ = pb.draws(&w, 4.0, true, &mut lod, &Around { stands: &c.stands, world: &world, dance: None, meeting: None, aside: false }, 0, 1.05);
        assert!(pb.body.sling.is_none(), "busy/hospitalized walker must clear sling when healed");
    }

    #[test]
    fn voice_moonshots_streaming_faces_and_murmur_histogram() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        c.bind_stream_slot(0, 0);
        let mut mix = IslandSoundscape::new(48_000.0);
        let mut producer = mix.take_stream_producer(0).expect("stream producer slot 0");
        let speaker_pos = c.walkers[0].pos + Vec3::Y * MOUTH;
        mix.set_listener(speaker_pos + Vec3::Z * 2.0, Vec3::NEG_Z, Vec3::ZERO);
        mix.set_stream_voice(0, speaker_pos, VoiceEffort::Conversational);

        let streamer = LiveContourStreamer::new(c.walkers[0].who as u64, VoiceEffort::Conversational, false)
            .with_sample_rate(48_000);
        let epoch = producer.epoch();
        let spans = [(10u8, 0.25f32), (12u8, 0.20f32)];
        assert!(streamer.stream_into_producer(&spans, &mut producer, epoch) > 0);

        let mut block = [[0.0f32; 2]; 480];
        let mut active = 0usize;
        for _ in 0..8 {
            c.stands.clock += 480.0 / 48_000.0;
            mix.render(&mut block);
            active = active.max(c.sync_streaming_faces(&mut mix, 0.01));
        }
        assert!(active >= 1, "streaming viseme must activate StreamingNpcVoice");
        let sv = c.stream_voice(0).expect("walker 0 streaming voice");
        assert!(sv.is_talking() && sv.current_weights().jaw > 0.02, "expected open jaw on vowel, got {:?}", sv.current_weights());
        let sf = c.stream_face(0).expect("walker 0 persisted FaceMuscleState");
        assert!(sf.values.iter().any(|&v| v > 0.02), "persisted FaceMuscleState must hold active lip-sync weights");
        c.unbind_stream_slot(0);
        assert_eq!(c.stream_face(0), Some(&FaceMuscleState::neutral()), "unbinding slot must reset persisted stream face");

        // CrowdMoodHistogram shifts distinctly between calm and panicked walkers.
        let eye = c.walkers[0].pos + Vec3::Z * 5.0;
        let calm = c.crowd_mood_histogram(eye);
        assert_eq!(calm.total_people, c.walkers.len() as u32);
        assert!(calm.panic < 0.05, "calm crowd should have near-zero panic: {calm:?}");
        for w in &c.walkers {
            c.stands.days.insert(w.who, Feels { afraid: 0.9, surprised: 0.8, ..Feels::CALM });
        }
        let panicked = c.crowd_mood_histogram(eye);
        assert!(panicked.panic > 0.7 && panicked.panic > calm.panic + 0.6, "panic histogram must shift: calm={calm:?} panicked={panicked:?}");
        c.sounds_at(&mut mix, eye);
    }

    #[test]
    fn voice_moonshots_closed_loop_acoustic_pulse_alerts_listener() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        let (plaza, _) = c.places.resolve(Place::Plaza(0.0, 0.0));
        let (p0, p1) = (0..24)
            .find_map(|k| {
                let a = k as f32 * std::f32::consts::TAU / 24.0;
                let mid = plaza + Vec2::from_angle(a) * 7.5;
                let side = Vec2::from_angle(a + std::f32::consts::FRAC_PI_2) * 3.0;
                let (q0, q1) = (mid - side, mid + side);
                let ok = [q0, q1].into_iter().all(|q| {
                    let y = c.nav.stand_height(&world, q);
                    !world.blocked(Vec3::new(q.x, y, q.y), 0.35)
                });
                ok.then_some((q0, q1))
            })
            .expect("clear open plaza spots for acoustic test");
        c.walkers[0].pos = Vec3::new(p0.x, c.nav.stand_height(&world, p0), p0.y);
        c.walkers[1].pos = Vec3::new(p1.x, c.nav.stand_height(&world, p1), p1.y);
        c.walkers[0].inside = None;
        c.walkers[1].inside = None;
        c.walkers[1].yaw = 0.0;
        c.bind_stream_slot(0, 0);
        // Aim::Taken walker must not turn on hearing an acoustic pulse.
        c.walkers[1].aim = Some(Aim::Taken);
        for w in &c.walkers {
            c.stands.cast.get_mut(w.who).at = w.pos;
        }
        let listener_who = c.walkers[1].who;
        assert!(c.stands.cast.get(listener_who).heard().is_none());

        let mut mix = IslandSoundscape::new(48_000.0);
        let mut producer = mix.take_stream_producer(0).expect("stream producer slot 0");
        let shout_pos = c.walkers[0].pos + Vec3::Y * MOUTH;
        mix.set_listener(c.walkers[1].pos + Vec3::Y * MOUTH, Vec3::NEG_Z, Vec3::ZERO);
        mix.set_stream_voice(0, shout_pos, VoiceEffort::Shouting);
        let streamer = LiveContourStreamer::new(c.walkers[0].who as u64, VoiceEffort::Shouting, false)
            .with_sample_rate(48_000);
        let epoch = producer.epoch();
        let spans = [(10u8, 0.30f32)];
        assert!(streamer.stream_into_producer(&spans, &mut producer, epoch) > 0);

        let mut block = [[0.0f32; 2]; 480];
        let mut heard_events = 0usize;
        for _ in 0..8 {
            c.stands.clock += 480.0 / 48_000.0;
            mix.render(&mut block);
            if !mix.acoustic_pulses().is_empty() {
                heard_events += c.react_to_acoustic_pulses(&mix, &world);
                if heard_events > 0 {
                    break;
                }
            }
        }
        assert!(!mix.acoustic_pulses().is_empty(), "shouting voice must emit an AcousticPulse");
        assert!(heard_events >= 1, "nearby listener must hear rendered shouting AcousticPulse");
        let (heard_at, _) = c.stands.cast.get(listener_who).heard().expect("listener must record heard memory");
        assert!(heard_at.distance(shout_pos) < 0.25, "heard position should match shout source");
        assert_eq!(c.walkers[1].yaw, 0.0, "Aim::Taken listener must not turn toward acoustic pulse");

        // Active listener (no Aim::Taken) does turn toward the streaming speaker.
        c.walkers[1].aim = None;
        assert!(c.react_to_acoustic_pulses(&mix, &world) >= 1);
        assert!(c.walkers[1].yaw.abs() > 0.01, "alerted idle listener must turn toward acoustic pulse");
    }

    #[test]
    fn voice_moonshots_prewarm_approaching_meeting_hits_cache() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        let (plaza, _) = c.places.resolve(Place::Plaza(0.0, 0.0));
        let (p0, p1) = (0..24)
            .find_map(|k| {
                let a = k as f32 * std::f32::consts::TAU / 24.0;
                let mid = plaza + Vec2::from_angle(a) * 7.5;
                let side = Vec2::from_angle(a + std::f32::consts::FRAC_PI_2) * 1.4;
                let (q0, q1) = (mid - side, mid + side);
                let ok = [q0, mid, q1].into_iter().all(|q| {
                    let y = c.nav.stand_height(&world, q);
                    !world.blocked(Vec3::new(q.x, y, q.y), 0.35)
                });
                ok.then_some((q0, q1))
            })
            .expect("open spot on plaza for prewarm test");
        c.walkers[0].pos = Vec3::new(p0.x, c.nav.stand_height(&world, p0), p0.y);
        c.walkers[1].pos = Vec3::new(p1.x, c.nav.stand_height(&world, p1), p1.y);
        let (w0, w1) = (c.walkers[0].who, c.walkers[1].who);
        for who in [w0, w1] {
            if let Some(life) = c.stands.cast.get_mut(who).life.as_mut() {
                life.needs.fill(0.0);
            }
        }
        c.stands.cast.get_mut(w0).at = c.walkers[0].pos;
        c.stands.cast.get_mut(w1).at = c.walkers[1].pos;
        assert!(c.stands.cast.pair_meet(w0, w1, Social::Talk, 10.0));
        c.meetings_on(&world);
        assert_eq!(c.meetings.len(), 1);
        assert!(!c.meetings[0].active(), "meeting should still be approaching");

        let warmed = c.prewarm_approaching_meetings();
        assert_eq!(warmed, 1, "should warm exactly 1 approaching meeting line");
        assert_eq!(c.prewarm_approaching_meetings(), 0, "already warmed meeting must not re-synthesize");

        let bytes = c.take_prewarmed_line(0).expect("stream_cache must hit for approaching meeting speaker");
        assert!(bytes.starts_with(foreplay_audio::VOICE_WIRE_MAGIC), "cached payload must be FPVS1 wire stream");
        let mut cursor = std::io::Cursor::new(&bytes[..]);
        let mut frame = foreplay_audio::PoppedVoiceFrame::default();
        let sample_rate = foreplay_audio::decode_frame_from_reader(&mut cursor, &mut frame)
            .expect("first FPVS1 frame must decode cleanly")
            .expect("expected at least one decoded frame");
        assert_eq!(sample_rate, PREWARM_SAMPLE_RATE);
        assert!(frame.len > 0);

        // Canceling the meeting cleans up any pending pre-warm key cleanly.
        c.cancel_meeting_prewarm(0);
        assert!(c.meetings[0].prewarm_key.is_none());
    }
}
