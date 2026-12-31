//! Characters for any game: guards, fighters, bystanders, companions and animals.
//!
//! The game puts its characters into a [`Cast`], tells it every frame where they
//! are, and reads an [`Order`] for each: where to go, what to face, what to do.
//! Bodies, animation, weapons and damage stay with the game.
//!
//! Nobody cheats. A character knows only what it has seen, heard or been told:
//! it notices slowly in the dark and at the edge of its eye, goes to look at a
//! noise, remembers where somebody was last seen, searches there, and in the
//! end gives up. Fighters take turns, so a crowd does not strike at once.
//!
//! ```
//! use bevy_math::Vec3;
//! use foreplay_eris::cast::{Cast, Character, Deed, Open, Role};
//!
//! let mut cast = Cast::new();
//! cast.enemies(1, 2);
//! let guard = cast.add(Character::new(Role::Fighter, 1, Vec3::ZERO).facing(Vec3::Z));
//! let hero = cast.add(Character::new(Role::Player, 2, Vec3::new(0.0, 0.0, 9.0)));
//! for _ in 0..180 {
//!     cast.step(1.0 / 60.0, &Open);
//!     cast.carry(1.0 / 60.0);
//! }
//! assert_eq!(cast.get(guard).foe().map(|f| f.who), Some(hero));
//! assert_ne!(cast.order(guard).deed, Deed::Stand);
//! ```
//!
//! # Using things
//!
//! Put fountains, benches and bars into [`Cast::things`] and give a character a
//! [`Life`]: its needs, its age and what it has come to like. When nothing more
//! urgent is going on it goes to what draws it most, keeps a spot there, and
//! gets [`Deed::Use`]. `foreplay_motion::using` shows how it is done.
//!
//! # Curiosity and play
//!
//! Give a character a [`Play`] and it looks at who and what is new to it when
//! nothing more urgent is going on, and plays with its own side and with
//! [`Cast::toys`]: [`Deed::Play`], with the rest in [`Cast::wish`].

use crate::acoustic::{ALERT_AUDIBILITY_THRESHOLD, HeardSound, audibility, db_at_distance};
use crate::brain::{Brain, Choice, Curve, End, FactId, Is, Mind, Reason, Task, TaskId, Watch};
use crate::inner::Feels;
use crate::play::{Act, Around, Play, Sight, Sort, Wish};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_ai::pulls::{Drawn, Field, Taste, ThingId};
use foreplay_ai::{
    CombatAttackTokenPool, CombatRoleToken, CrowdAgent, CrowdAvoidance, CrowdConfig, EntityId,
    EyeTargetObservation, EyesAcuityConfig, evaluate_target_visibility,
};
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

pub type Who = u32;

/// What a character asks of the game's world.
pub trait Ground {
    /// Nothing stands between two points.
    fn sees(&self, from: Vec3, to: Vec3) -> bool;

    /// The next point to walk to on the way there. A game with walls gives the
    /// next corner of its path.
    fn way(&self, _from: Vec3, to: Vec3) -> Vec3 {
        to
    }

    /// A spot near `at` hidden from `threat`, if there is one.
    fn cover(&self, _at: Vec3, _threat: Vec3) -> Option<Vec3> {
        None
    }

    /// How light it is there, from 0 to 1.
    fn light(&self, _at: Vec3) -> f32 {
        1.0
    }
}

/// An open field in daylight.
#[derive(Clone, Copy, Debug, Default)]
pub struct Open;

impl Ground for Open {
    fn sees(&self, _: Vec3, _: Vec3) -> bool {
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    /// Seen, heard and fought by the others, but moved by a person.
    Player,
    /// Keeps a post or walks a round, and fights enemies.
    Fighter,
    /// Follows a leader and fights enemies.
    Companion,
    /// Goes about its day, runs from danger and calls for help.
    Bystander,
    /// Eats, listens, and runs from its enemies.
    Prey,
    /// Hunts its enemies when hungry.
    Hunter,
}

/// A face-to-face social gesture or conversation between two characters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Social {
    Wave,
    Handshake,
    Hug,
    HoldHands,
    Talk,
    Argue,
}

impl Social {
    /// Target horizontal spacing between partners for [`foreplay_motion::duo`], metres.
    #[must_use]
    pub const fn spacing(self) -> f32 {
        match self {
            Self::Wave => 2.6,
            Self::Handshake => 1.06,
            Self::Hug => 1.0,
            Self::HoldHands => 0.72,
            Self::Talk => 1.15,
            Self::Argue => 1.35,
        }
    }
}

/// What a character is doing now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Deed {
    Stand,
    /// On its round, or strolling.
    Walk,
    /// Goes to see what a noise or a shape was.
    LookInto,
    /// Goes to where somebody was last seen, and looks around there.
    Search,
    /// Goes for somebody it sees.
    Chase(Who),
    /// Keeps moving around somebody, waiting for a turn.
    Circle(Who),
    Strike(Who),
    Shoot(Who),
    /// Throws itself out of the way: `go` says to where.
    Dodge(Who),
    Hide,
    Flee,
    /// Shouts to its own side, or for help.
    Call,
    Follow(Who),
    /// Eats what it caught or what grows here.
    Eat,
    Rest,
    /// Goes to a spot at a thing and uses it: `go` is empty once it is there.
    Use(ThingId),
    /// Out of curiosity or for fun: see [`Cast::wish`].
    Play(Act),
    /// Meets another character face-to-face: `go` leads to the duo spacing spot.
    Meet(Who, Social),
}

/// What makes somebody use things. Without one, a character does not.
#[derive(Clone, Debug, PartialEq)]
pub struct Life {
    pub age: f32,
    /// How much it needs of each kind, from 0 to 1, in the order the things
    /// were told ([`foreplay_ai::pulls::Thing::gives`]). The game lets them grow.
    pub needs: Vec<f32>,
    pub taste: Taste,
    /// How much weaker a pull may be and still be followed now and then.
    pub loose: f32,
    using: Option<Using>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Using {
    thing: ThingId,
    spot: Vec3,
    /// Since when it is there.
    there: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Meeting {
    with: Who,
    kind: Social,
    /// Duration (seconds) once both partners have arrived and begun.
    duration: f64,
    /// Safety deadline for walking to the meeting spots before arrival.
    approach_until: f64,
    /// Interaction deadline, set once both partners arrive via `begin_meeting`.
    until: Option<f64>,
    at: Vec3,
}

impl Meeting {
    fn expired(self, now: f64) -> bool {
        self.until.map_or(now >= self.approach_until, |end| now >= end)
    }
}

const MEETING_APPROACH_SECS: f64 = 20.0;

impl Life {
    #[must_use]
    pub fn new(age: f32, needs: Vec<f32>) -> Self {
        Self {
            age,
            needs,
            taste: Taste::default(),
            loose: 0.12,
            using: None,
        }
    }

    /// The thing it uses, or is on its way to.
    #[must_use]
    pub fn using(&self) -> Option<ThingId> {
        self.using.map(|u| u.thing)
    }
}

/// What the game should make a character do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Order {
    pub deed: Deed,
    pub go: Option<Vec3>,
    pub run: bool,
    /// As fast as it can, down to `spare`.
    pub sprint: bool,
    /// Stamina it means to keep for what comes after, from 0 to 1.
    pub spare: f32,
    pub face: Option<Vec3>,
}

const STAND: Order = Order {
    deed: Deed::Stand,
    go: None,
    run: false,
    sprint: false,
    spare: 0.0,
    face: None,
};

/// What a character believes about somebody it fights or fears.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Foe {
    pub who: Who,
    /// Where it was last known to be.
    pub at: Vec3,
    pub when: f64,
    /// From 0 (did something move there?) to 1 (certain).
    pub sure: f32,
    pub seen_now: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Noise {
    Steps,
    /// A shot, a blast, a crash.
    Bang,
    Scream,
    /// A character telling its own side where an enemy is.
    Alarm(Who),
}

#[derive(Clone, Copy, Debug)]
struct Sound {
    noise: Noise,
    at: Vec3,
    reach: f32,
    from: Option<Who>,
    when: f64,
}

/// One character. The public fields are the game's to change.
#[derive(Clone, Debug)]
pub struct Character {
    pub role: Role,
    pub side: u8,
    pub at: Vec3,
    pub face: Vec3,
    pub velocity: Vec3,
    /// From 0 (down) to 1.
    pub health: f32,
    pub crouched: bool,
    pub radius: f32,
    pub walk: f32,
    pub run: f32,
    pub eyes: EyesAcuityConfig,
    /// How far it can strike, and shoot (0 without a gun).
    pub reach: f32,
    pub range: f32,
    /// From 0 to 1.
    pub bold: f32,
    pub hunger: f32,
    /// Breath left for sprinting, climbing and rolling, from 0 to 1. The game
    /// keeps it, if its bodies tire.
    pub stamina: f32,
    /// Stamina a dodge takes. `None` for those who cannot.
    pub dodge: Option<f32>,
    /// The next corner of its way, when the game finds ways by itself.
    pub via: Option<Vec3>,
    /// Seconds until a lost enemy is forgotten.
    pub memory: f32,
    pub leader: Option<Who>,
    /// Points of its round. One point is a post.
    pub round: Vec<Vec3>,
    /// Needs and habits, for those who use things.
    pub life: Option<Box<Life>>,
    /// How curious and playful it is, for those who are.
    pub play: Option<Box<Play>>,
    wish: Option<Wish>,
    brain: Brain,
    foe: Option<Foe>,
    heard: Option<(Vec3, f64)>,
    /// What it runs from, when it is not one enemy.
    danger: Option<(Vec3, f64)>,
    hurt_at: f64,
    /// When it last made out an enemy it did not know of, and last saw one fall.
    met_at: f64,
    won_at: f64,
    last_health: f32,
    leg: usize,
    cover: Option<Vec3>,
    thought: f64,
    next: f64,
    order: Order,
    meeting: Option<Meeting>,
    social_cool: f64,
}

impl Character {
    pub fn new(role: Role, side: u8, at: Vec3) -> Self {
        let mut eyes = EyesAcuityConfig::default();
        if matches!(role, Role::Prey) {
            // Eyes on the sides of the head.
            eyes.peripheral_half_fov_radians = 2.6;
            eyes.peripheral_range = 32.0;
        } else {
            eyes.foveal_range = 45.0;
            eyes.peripheral_range = 24.0;
        }
        Self {
            role,
            side,
            at,
            face: Vec3::Z,
            velocity: Vec3::ZERO,
            health: 1.0,
            crouched: false,
            radius: 0.35,
            walk: 1.4,
            run: if matches!(role, Role::Prey | Role::Hunter) {
                9.0
            } else {
                5.2
            },
            eyes,
            reach: 1.9,
            range: 0.0,
            bold: 0.5,
            hunger: 0.5,
            stamina: 1.0,
            dodge: None,
            via: None,
            memory: 25.0,
            leader: None,
            round: vec![at],
            life: None,
            play: None,
            wish: None,
            brain: Brain::new(Arc::clone(&minds(role).mind), 0),
            foe: None,
            heard: None,
            danger: None,
            hurt_at: f64::MIN,
            met_at: f64::MIN,
            won_at: f64::MIN,
            last_health: 1.0,
            leg: 0,
            cover: None,
            thought: 0.0,
            next: 0.0,
            order: STAND,
            meeting: None,
            social_cool: 0.0,
        }
    }

    /// Looks this way: a direction, not a place.
    pub fn facing(mut self, to: Vec3) -> Self {
        self.face = to;
        self
    }

    pub fn gun(mut self, range: f32) -> Self {
        self.range = range;
        self
    }

    pub fn bold(mut self, bold: f32) -> Self {
        self.bold = bold;
        self
    }

    pub fn round(mut self, round: Vec<Vec3>) -> Self {
        self.round = round;
        self
    }

    pub fn living(mut self, life: Life) -> Self {
        self.life = Some(Box::new(life));
        self
    }

    pub fn playing(mut self, play: Play) -> Self {
        self.play = Some(Box::new(play));
        self
    }

    pub fn following(mut self, leader: Who) -> Self {
        self.leader = Some(leader);
        self
    }

    /// Can throw itself out of the way for this much stamina.
    pub fn nimble(mut self, cost: f32) -> Self {
        self.dodge = Some(cost);
        self
    }

    /// Whom it is after or afraid of.
    pub fn foe(&self) -> Option<&Foe> {
        self.foe.as_ref()
    }

    /// Where it hides, or means to.
    pub fn cover(&self) -> Option<Vec3> {
        self.cover
    }

    /// Last place a sound caught its attention, and when.
    pub fn heard(&self) -> Option<(Vec3, f64)> {
        self.heard
    }

    fn eye(&self) -> Vec3 {
        self.at + Vec3::Y * if self.crouched { 0.9 } else { 1.6 }
    }
}

/// Everybody who is up and about.
#[derive(Debug, Default)]
pub struct Cast {
    now: f64,
    all: Vec<Character>,
    hostile: Vec<(u8, u8)>,
    sounds: Vec<Sound>,
    /// Who may attack whom now, by the one attacked.
    turns: BTreeMap<Who, CombatAttackTokenPool>,
    /// Characters by square of ground, rebuilt only when `grid_dirty`.
    grid: Vec<((i32, i32), Who)>,
    /// Set whenever characters are added/renewed, accessed mutably, or cross a square.
    grid_dirty: bool,
    /// Reusable scratch buffer of player positions for [`Cast::step`].
    players_buf: Vec<Vec3>,
    /// Turns given by hand, for bosses and duels: melee, flank, guns.
    pub at_once: Option<(usize, usize, usize)>,
    /// What can be used here, and what draws people or keeps them away.
    pub things: Field,
    /// Loose things to play with. The game moves them; their ids start at
    /// [`Cast::TOYS`], above those of all characters.
    pub toys: Vec<Sight>,
    /// The time of day, 0 to 24.
    pub hour: f32,
    /// Next time opportunistic friendly social pairing runs.
    social_next: f64,
}

const SQUARE: f32 = 16.0;
/// Maximum horizontal query radius accepted by [`Cast::around`], in metres.
/// Rejects `NaN`/`±inf`/extreme radii in O(1) to prevent range-loop DoS.
const MAX_AROUND_RADIUS: f32 = 4096.0;
/// Near enough to a spot to begin, metres.
const AT_SPOT: f32 = 0.15;

fn cell_coord_f64(v: f64) -> i32 {
    if !v.is_finite() {
        return 0;
    }
    (v / f64::from(SQUARE))
        .floor()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
}

fn square(p: Vec3) -> (i32, i32) {
    (
        cell_coord_f64(f64::from(p.x)),
        cell_coord_f64(f64::from(p.z)),
    )
}

impl Cast {
    pub const TOYS: u32 = 1 << 31;

    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, mut c: Character) -> Who {
        let who = self.all.len() as Who;
        c.brain = Brain::new(Arc::clone(c.brain.mind()), who);
        c.thought = self.now;
        // Not everybody thinks in the same frame.
        c.next = self.now + f64::from(who % 8) * 0.03;
        self.all.push(c);
        self.grid_dirty = true;
        who
    }

    /// Somebody new in an old place, who knows nothing of what was before.
    pub fn renew(&mut self, who: Who, c: Character) {
        let last = self.all.len() - 1;
        self.end_meeting(who);
        self.let_go(who);
        self.add(c);
        self.all.swap_remove(who as usize);
        self.grid_dirty = true;
        debug_assert_eq!(self.all.len(), last + 1);
    }

    /// These two sides fight, or one eats the other.
    pub fn enemies(&mut self, a: u8, b: u8) {
        self.hostile.push((a, b));
    }

    pub fn against(&self, a: u8, b: u8) -> bool {
        self.hostile.iter().any(|h| *h == (a, b) || *h == (b, a))
    }

    pub fn get(&self, who: Who) -> &Character {
        &self.all[who as usize]
    }

    pub fn get_mut(&mut self, who: Who) -> &mut Character {
        self.grid_dirty = true;
        &mut self.all[who as usize]
    }

    pub fn len(&self) -> usize {
        self.all.len()
    }

    pub fn is_empty(&self) -> bool {
        self.all.is_empty()
    }

    pub fn order(&self, who: Who) -> Order {
        self.all[who as usize].order
    }

    /// Something can be heard `reach` metres away, half as far through walls.
    pub fn noise(&mut self, noise: Noise, at: Vec3, reach: f32, from: Option<Who>) {
        self.sounds.push(Sound {
            noise,
            at,
            reach,
            from,
            when: self.now,
        });
    }

    /// Broadcasts a rendered sound at its exact acoustic source origin `pos`
    /// (metres — e.g. speaker mouth height `foot + Vec3::Y * 1.5`, **not** a
    /// foot position) with source level `db_spl_1m` against `crowd_ambient_db`,
    /// using exact inverse-square attenuation from each listener's ear/eye
    /// height and `ground.sees(eye, pos)` wall occlusion with no implicit
    /// vertical offset.
    ///
    /// Listeners with `audibility >= 0.35` record `heard` memory, turn toward
    /// `pos` (when not engaged with a visible foe), and wake on the next
    /// [`Cast::step`]. Returns every living listener (excluding `source`) that
    /// received `audibility > 0.0`.
    pub fn hear_acoustic(
        &mut self,
        source: Option<Who>,
        pos: Vec3,
        db_spl_1m: f32,
        crowd_ambient_db: f32,
        ground: &dyn Ground,
    ) -> Vec<HeardSound> {
        if !pos.is_finite() || !db_spl_1m.is_finite() || !crowd_ambient_db.is_finite() {
            return Vec::new();
        }
        let now = self.now;
        let mut heard_by = Vec::new();
        for i in 0..self.all.len() {
            let listener = i as Who;
            if source == Some(listener) {
                continue;
            }
            let (eye, health) = {
                let c = &self.all[i];
                (c.eye(), c.health)
            };
            if health <= 0.0 {
                continue;
            }
            let dist = eye.distance(pos);
            // Fast unoccluded cull avoids raycasting listeners beyond hearing range.
            if db_at_distance(db_spl_1m, dist, false, crowd_ambient_db) <= 0.0 {
                continue;
            }
            let occluded = !ground.sees(eye, pos);
            let snr_db = db_at_distance(db_spl_1m, dist, occluded, crowd_ambient_db);
            let aud = audibility(db_spl_1m, dist, occluded, crowd_ambient_db);
            if aud <= 0.0 {
                continue;
            }
            heard_by.push(HeardSound {
                listener,
                audibility: aud,
                snr_db,
                occluded,
            });
            if aud >= ALERT_AUDIBILITY_THRESHOLD {
                let c = &mut self.all[i];
                c.heard = Some((pos, now));
                if c.role != Role::Player {
                    c.next = now;
                    if c.foe.is_none_or(|f| !f.seen_now) {
                        let to_src = (pos - c.at).with_y(0.0);
                        if to_src.length_squared() > 1e-4 {
                            c.face = to_src.normalize();
                        }
                        if c.order.deed == Deed::Stand {
                            c.order.face = Some(pos);
                        }
                    }
                }
            }
        }
        heard_by
    }

    /// Lets a character know where an enemy is, as if somebody had pointed.
    pub fn tell(&mut self, who: Who, foe: Who, at: Vec3) {
        let now = self.now;
        let c = &mut self.all[who as usize];
        c.foe = Some(Foe {
            who: foe,
            at,
            when: now,
            sure: 1.0,
            seen_now: c.foe.is_some_and(|f| f.who == foe && f.seen_now),
        });
        c.next = now;
    }

    /// Somebody is done with the thing they were using: it filled their needs
    /// and went well (up to 1) or badly (down to -1), which they remember.
    /// Happens by itself with 0.5 after the thing's `seconds` at the spot.
    pub fn used(&mut self, who: Who, went: f32) {
        let now = self.now;
        let c = &mut self.all[who as usize];
        let Some(life) = c.life.as_mut() else { return };
        let Some(u) = life.using.take() else { return };
        for &(need, much) in &self.things.thing(u.thing).gives {
            if let Some(n) = life.needs.get_mut(need as usize) {
                *n = (*n - much).max(0.0);
            }
        }
        life.taste.learn(u.thing, went, now);
        self.things.leave(u.thing, who);
        c.brain.end(End::Done, now);
        c.order = STAND;
        c.next = c.next.min(now + 0.5);
    }

    /// Somebody else, the player for one, takes the spot it was on its way to.
    /// It still wants what it wanted, and looks for another place.
    pub fn makes_way(&mut self, who: Who) {
        self.let_go(who);
        let c = &mut self.all[who as usize];
        c.brain.end(End::Done, self.now);
        c.order = STAND;
        c.next = c.next.min(self.now + 0.5);
    }

    /// Gives up its spot.
    fn let_go(&mut self, who: Who) {
        if let Some(u) = self.all[who as usize]
            .life
            .as_mut()
            .and_then(|l| l.using.take())
        {
            self.things.leave(u.thing, who);
        }
    }

    fn threatened_or_hurt(&self, c: &Character) -> bool {
        let recently_hurt =
            c.hurt_at.is_finite() && c.hurt_at > -1e300 && (self.now - c.hurt_at) < 4.0;
        c.health <= 0.0
            || c.health < c.last_health - 0.001
            || c.health < 0.5
            || recently_hurt
            || c.foe.is_some()
            || c.danger.is_some()
    }

    fn meeting_order(&self, me: Who, m: Meeting) -> Order {
        let c = &self.all[me as usize];
        let other = &self.all[m.with as usize];
        let far = c.at.xz().distance(m.at.xz());
        Order {
            deed: Deed::Meet(m.with, m.kind),
            go: (far > 0.05).then_some(m.at),
            run: false,
            face: Some(other.at),
            ..STAND
        }
    }

    /// Ends any active dyadic [`Deed::Meet`] involving `who` and its partner,
    /// resetting both orders to [`STAND`] with a brief social cooldown.
    pub fn end_meeting(&mut self, who: Who) {
        if (who as usize) >= self.all.len() {
            return;
        }
        let Some(m) = self.all[who as usize].meeting.take() else {
            return;
        };
        let cool = self.now + 18.0;
        let a = &mut self.all[who as usize];
        a.social_cool = a.social_cool.max(cool);
        if matches!(a.order.deed, Deed::Meet(_, _)) {
            a.order = STAND;
            a.next = a.next.min(self.now);
        }
        if (m.with as usize) < self.all.len() {
            let b = &mut self.all[m.with as usize];
            if b.meeting.is_some_and(|o| o.with == who) {
                b.meeting = None;
                b.social_cool = b.social_cool.max(cool);
                if matches!(b.order.deed, Deed::Meet(_, _)) {
                    b.order = STAND;
                    b.next = b.next.min(self.now);
                }
            }
        }
    }

    /// Starts the interaction clock for an active dyadic [`Deed::Meet`] once
    /// both partners have arrived and faced each other, so walking time does
    /// not cut off handshakes, hugs, or waves.
    ///
    /// Returns `true` if a mutual meeting involving `who` is active.
    pub fn begin_meeting(&mut self, who: Who) -> bool {
        if (who as usize) >= self.all.len() {
            return false;
        }
        let Some(mut ma) = self.all[who as usize].meeting else {
            return false;
        };
        let partner = ma.with;
        if (partner as usize) >= self.all.len() {
            return false;
        }
        let Some(mut mb) = self.all[partner as usize].meeting else {
            return false;
        };
        if mb.with != who {
            return false;
        }
        if ma.until.is_none() || mb.until.is_none() {
            let until = Some(self.now + ma.duration.max(mb.duration));
            ma.until = until;
            mb.until = until;
            self.all[who as usize].meeting = Some(ma);
            self.all[partner as usize].meeting = Some(mb);
        }
        true
    }

    /// Pairs two characters into a synchronized face-to-face [`Deed::Meet`]
    /// with duo-compatible facing and spacing for `seconds`.
    ///
    /// Rejects invalid or identical ids, player roles, hostile sides, or
    /// threatened/hurt characters.
    pub fn pair_meet(&mut self, a: Who, b: Who, kind: Social, seconds: f32) -> bool {
        if a == b
            || (a as usize) >= self.all.len()
            || (b as usize) >= self.all.len()
            || !seconds.is_finite()
            || seconds <= 0.0
        {
            return false;
        }
        let (ca, cb) = (&self.all[a as usize], &self.all[b as usize]);
        if ca.role == Role::Player
            || cb.role == Role::Player
            || self.against(ca.side, cb.side)
            || self.threatened_or_hurt(ca)
            || self.threatened_or_hurt(cb)
        {
            return false;
        }
        self.end_meeting(a);
        self.end_meeting(b);
        self.let_go(a);
        self.let_go(b);

        let (at_a, at_b) = (self.all[a as usize].at, self.all[b as usize].at);
        let fallback = self.all[a as usize]
            .face
            .with_y(0.0)
            .normalize_or(Vec3::Z);
        let dir = (at_b - at_a).with_y(0.0).normalize_or(fallback);
        let mid = (at_a + at_b) * 0.5;
        let half = 0.5 * kind.spacing();
        let spot_a = (mid - dir * half).with_y(at_a.y);
        let spot_b = (mid + dir * half).with_y(at_b.y);
        let duration = f64::from(seconds);
        let approach_until = self.now + MEETING_APPROACH_SECS;

        let ma = Meeting {
            with: b,
            kind,
            duration,
            approach_until,
            until: None,
            at: spot_a,
        };
        let mb = Meeting {
            with: a,
            kind,
            duration,
            approach_until,
            until: None,
            at: spot_b,
        };
        self.all[a as usize].meeting = Some(ma);
        self.all[b as usize].meeting = Some(mb);
        let order_a = self.meeting_order(a, ma);
        let order_b = self.meeting_order(b, mb);
        self.all[a as usize].order = order_a;
        self.all[b as usize].order = order_b;
        true
    }

    /// What shows on its face: a start when an enemy turns up or a blow lands,
    /// then anger or fear, by how bold it is, how badly hurt and who it is; relief
    /// when the enemy falls. For whoever draws it: nothing here decides by it.
    pub fn feels(&self, who: Who) -> Feels {
        let c = &self.all[who as usize];
        if c.health <= 0.0 {
            return Feels::CALM;
        }
        let since = |when: f64| (self.now - when) as f32;
        // Full for `hold` seconds, then fading.
        let fades = |when: f64, hold: f32, over: f32| (-(since(when) - hold).max(0.0) / over).exp();
        let pain = fades(c.hurt_at, 0.6, 2.5);
        let threat = if c.role == Role::Player {
            // Nobody thinks for the player: as much as it is hunted.
            self.all
                .iter()
                .filter_map(|o| {
                    o.foe
                        .filter(|f| f.who == who && f.seen_now && o.health > 0.0)
                })
                .map(|f| f.sure)
                .fold(0.0, f32::max)
        } else {
            let foe = c
                .foe
                .map_or(0.0, |f| f.sure * if f.seen_now { 1.0 } else { 0.7 });
            let danger = c.danger.map_or(0.0, |d| fades(d.1, 4.0, 6.0));
            foe.max(0.8 * danger)
        };
        let armed = matches!(
            c.role,
            Role::Player | Role::Fighter | Role::Companion | Role::Hunter
        );
        let nerve = if armed {
            0.55 + 0.45 * c.bold
        } else {
            0.25 * c.bold
        };
        let weak = 1.0 - c.health;
        // Whoever runs has stopped being angry.
        let runs = matches!(c.order.deed, Deed::Flee);
        let dread = (1.0 - nerve + 0.6 * weak * weak + if runs { 0.4 } else { 0.0 }).min(1.0);
        let bereft = c.leader.is_some_and(|l| self.all[l as usize].health <= 0.0);
        let mut out = Feels {
            happy: 0.45 * fades(c.won_at, 1.0, 3.0) * c.health * (1.0 - threat),
            sad: 0.35 * weak * weak + if bereft { 0.5 } else { 0.0 },
            angry: threat * (1.0 - dread) * (0.85 + 0.15 * pain),
            afraid: threat * dread,
            disgusted: 0.0,
            surprised: (0.9 * fades(c.met_at, 0.25, 0.4)).max(0.4 * fades(c.hurt_at, 0.05, 0.15)),
            // The blow first, and only then what comes of it.
            pain: fades(c.hurt_at, 0.35, 0.7) * (0.7 + 0.3 * weak),
        }
        .and(
            Feels {
                angry: 0.5 * nerve,
                afraid: 0.5 * (1.0 - nerve),
                ..Feels::CALM
            },
            pain,
        );
        if let Deed::Meet(_, social) = c.order.deed {
            let social_feel = match social {
                Social::Argue => Feels {
                    angry: 0.55,
                    ..Feels::CALM
                },
                Social::Wave
                | Social::Handshake
                | Social::Hug
                | Social::HoldHands
                | Social::Talk => Feels {
                    happy: 0.35 * c.health * (1.0 - threat),
                    ..Feels::CALM
                },
            };
            out = out.and(social_feel, 1.0);
        }
        out
    }

    /// What it is doing and what moved it to, in a few words: the task, then
    /// the facts that weighed most.
    pub fn thought(&self, who: Who) -> String {
        let b = &self.all[who as usize].brain;
        let Some(d) = b.doing() else {
            return "nothing".into();
        };
        let mut out = b.mind().tasks[d.task.0 as usize].name.clone();
        let mut sep = ": ";
        for r in self
            .why(who)
            .iter()
            // What let it, as well as what drew it or held it back.
            .filter(|r| {
                if r.gate {
                    r.value > 0.5 && r.gives > 0.5
                } else {
                    r.gives.abs() > 0.02
                }
            })
            .take(3)
        {
            out += sep;
            out += &if r.gate {
                r.fact.clone()
            } else {
                format!("{} {:+.2}", r.fact, r.gives)
            };
            sep = ", ";
        }
        out
    }

    /// Gives a character another role, keeping what it knows.
    pub fn turn_into(&mut self, who: Who, role: Role) {
        let c = &mut self.all[who as usize];
        c.role = role;
        c.brain.change_mind(Arc::clone(&minds(role).mind));
        c.next = self.now;
    }

    /// Why it does what it does: facts and what each of them gave.
    pub fn why(&self, who: Who) -> Vec<Reason> {
        let b = &self.all[who as usize].brain;
        b.doing().map_or(Vec::new(), |d| b.explain(d.task, &[]))
    }

    fn rebuild_grid(&mut self) {
        self.grid.clear();
        self.grid.extend(
            self.all
                .iter()
                .enumerate()
                .filter(|(_, c)| c.health > 0.0)
                .map(|(i, c)| (square(c.at), i as Who)),
        );
        self.grid.sort_unstable();
        self.grid_dirty = false;
    }

    /// Lives through `dt` seconds. Characters near a player think four times a
    /// second, the ones far off every two seconds.
    pub fn step(&mut self, dt: f32, ground: &impl Ground) {
        self.now += f64::from(dt);
        if self.grid_dirty {
            self.rebuild_grid();
        }
        let mut players = std::mem::take(&mut self.players_buf);
        players.clear();
        players.extend(
            self.all
                .iter()
                .filter(|c| c.role == Role::Player)
                .map(|c| c.at),
        );
        for i in 0..self.all.len() {
            let c = &mut self.all[i];
            if c.role == Role::Player {
                if c.health < c.last_health - 0.001 {
                    c.hurt_at = self.now;
                }
                c.last_health = c.health;
                continue;
            }
            if c.health <= 0.0 {
                if c.order != STAND || c.brain.doing().is_some() {
                    self.fall(i as Who);
                }
                continue;
            }
            if c.health < c.last_health - 0.001 {
                // Pain does not wait for its turn to think.
                c.hurt_at = self.now;
                c.next = self.now;
            }
            c.last_health = c.health;
            if let Some(m) = self.all[i].meeting {
                let expired = m.expired(self.now);
                let partner_broken = match self.all.get(m.with as usize) {
                    Some(other) => {
                        self.threatened_or_hurt(other) || self.against(self.all[i].side, other.side)
                    }
                    None => true,
                };
                let broken = self.threatened_or_hurt(&self.all[i]) || partner_broken;
                if expired || broken {
                    self.end_meeting(i as Who);
                }
            }
            self.all[i].brain.pass_steps(self.now);
            if self.all[i].next <= self.now {
                let at = self.all[i].at;
                let far = players
                    .iter()
                    .map(|p| p.distance(at))
                    .fold(f32::INFINITY, f32::min);
                let pause = if players.is_empty() || far < 45.0 {
                    0.25
                } else if far < 130.0 {
                    0.6
                } else {
                    2.0
                };
                self.all[i].next = self.now + pause;
                self.think(i as Who, ground);
            }
            if let Some(m) = self.all[i].meeting {
                let order = self.meeting_order(i as Who, m);
                self.all[i].order = order;
            }
            self.steer(i as Who, ground, &players);
        }
        self.players_buf = players;
        if self.now >= self.social_next && self.now >= 0.5 {
            self.social_next = self.now + 1.0;
            self.pair_opportunistic(ground);
        }
        let now = self.now;
        // Kept as long as the slowest thinker needs.
        self.sounds.retain(|s| now - s.when < 2.1);
    }

    /// Gently pairs idle, unthreatened, healthy `Bystander` / `Companion`
    /// characters with `Life` within `1.2..=5.5 m` into friendly greetings or
    /// short talks.
    fn pair_opportunistic(&mut self, ground: &impl Ground) {
        let tick = self.now.floor() as u64;
        let eligible = |cast: &Self, who: Who| -> bool {
            let c = &cast.all[who as usize];
            matches!(c.role, Role::Bystander | Role::Companion)
                && c.life.as_ref().is_some_and(|l| l.using().is_none())
                && c.meeting.is_none()
                && c.social_cool <= cast.now
                && !cast.threatened_or_hurt(c)
                && matches!(c.order.deed, Deed::Stand | Deed::Walk)
                && c.leader
                    .is_none_or(|l| cast.all[l as usize].at.distance(c.at) < 6.0)
        };
        let n = self.all.len() as Who;
        for a in 0..n {
            if !eligible(self, a) {
                continue;
            }
            let (at_a, eye_a, side_a) = (
                self.all[a as usize].at,
                self.all[a as usize].eye(),
                self.all[a as usize].side,
            );
            let mut chosen: Option<(Who, Social, f32)> = None;
            self.around(at_a, 5.5, |b, cb| {
                if chosen.is_some() || b <= a || !eligible(self, b) {
                    return;
                }
                if self.against(side_a, cb.side) {
                    return;
                }
                let dist = at_a.xz().distance(cb.at.xz());
                if !(1.2..=5.5).contains(&dist) || !ground.sees(eye_a, cb.eye()) {
                    return;
                }
                let mut h = u64::from(a).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ u64::from(b).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    ^ tick.wrapping_mul(0x94D0_49BB_1331_11EB);
                h ^= h >> 30;
                h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                h ^= h >> 27;
                if (h & 0xFF) < 64 {
                    let (kind, seconds) = if dist > 2.4 && ((h >> 8) & 3) == 0 {
                        (Social::Wave, 3.2)
                    } else {
                        match (h >> 8) % 3 {
                            0 => (Social::Wave, 3.0),
                            1 => (Social::Handshake, 4.0),
                            _ => (Social::Talk, 6.0),
                        }
                    };
                    chosen = Some((b, kind, seconds));
                }
            });
            if let Some((b, kind, seconds)) = chosen {
                self.pair_meet(a, b, kind, seconds);
            }
        }
    }

    /// Moves everybody by the velocity they want, for games and tests that have
    /// no bodies of their own.
    pub fn carry(&mut self, dt: f32) {
        for c in self
            .all
            .iter_mut()
            .filter(|c| c.health > 0.0 && c.role != Role::Player)
        {
            let before = square(c.at);
            c.at += c.velocity * dt;
            if square(c.at) != before {
                self.grid_dirty = true;
            }
            let to = c.order.face.map_or(c.velocity, |f| f - c.at).with_y(0.0);
            if to.length_squared() > 0.01 {
                // Turns about as fast as a person does.
                c.face = c
                    .face
                    .lerp(to.normalize(), (dt * 7.0).min(1.0))
                    .normalize_or(to.normalize());
            }
        }
    }

    fn fall(&mut self, who: Who) {
        self.end_meeting(who);
        self.let_go(who);
        let now = self.now;
        for t in self.turns.values_mut() {
            t.release_token(who, now as f32);
        }
        let c = &mut self.all[who as usize];
        c.brain.end(End::Failed, now);
        (c.order, c.velocity, c.foe) = (STAND, Vec3::ZERO, None);
    }

    /// Calls `f` for everybody alive within `radius`.
    fn around(&self, at: Vec3, radius: f32, mut f: impl FnMut(Who, &Character)) {
        if self.grid.is_empty()
            || !at.is_finite()
            || !radius.is_finite()
            || radius < 0.0
            || radius > MAX_AROUND_RADIUS
        {
            return;
        }
        let r = f64::from(radius);
        let lo = (
            cell_coord_f64(f64::from(at.x) - r),
            cell_coord_f64(f64::from(at.z) - r),
        );
        let hi = (
            cell_coord_f64(f64::from(at.x) + r),
            cell_coord_f64(f64::from(at.z) + r),
        );
        let min_x = self.grid[0].0.0;
        let max_x = self.grid[self.grid.len() - 1].0.0;
        let x0 = lo.0.max(min_x);
        let x1 = hi.0.min(max_x);
        if x0 > x1 || lo.1 > hi.1 {
            return;
        }
        let r_sq = radius * radius;
        for x in x0..=x1 {
            let from = self.grid.partition_point(|g| g.0 < (x, lo.1));
            for &(_, who) in self.grid[from..].iter().take_while(|g| g.0 <= (x, hi.1)) {
                let c = &self.all[who as usize];
                if c.at.distance_squared(at) <= r_sq {
                    f(who, c);
                }
            }
        }
    }

    /// Uses its eyes and ears. What it learns goes into `foe`, `heard` and `danger`.
    fn sense(&mut self, me: Who, ground: &impl Ground) {
        let c = &self.all[me as usize];
        let now = self.now;
        let dt = (now - c.thought) as f32;
        let eye = c.eye();
        let far = c.eyes.foveal_range.max(c.eyes.peripheral_range);
        let mut foe = c.foe.map(|f| Foe {
            seen_now: false,
            ..f
        });
        // The nearest enemy it can make out, with a liking for the one it is after.
        let mut best: Option<(f32, Foe)> = None;
        self.around(c.at, far, |who, o| {
            if who == me || !self.against(c.side, o.side) {
                return;
            }
            let mut target = EyeTargetObservation::new(EntityId(u64::from(who)), o.eye());
            target.speed_mps = o.velocity.length();
            target.crouching = o.crouched;
            target.illumination = ground.light(o.at);
            let result = evaluate_target_visibility(&c.eyes, eye, c.face, &target);
            if !result.detected || !ground.sees(eye, o.eye()) {
                return;
            }
            let before = foe.filter(|f| f.who == who).map_or(0.0, |f| f.sure);
            let sure = (before
                + result.visibility_score * c.eyes.base_detection_rate_per_sec * dt.min(0.7))
            .min(1.0);
            let worth = c.at.distance(o.at) * if before > 0.0 { 0.7 } else { 1.0 } - sure * 5.0;
            if best.is_none_or(|b| worth < b.0) {
                best = Some((
                    worth,
                    Foe {
                        who,
                        at: o.at,
                        when: now,
                        sure,
                        seen_now: true,
                    },
                ));
            }
        });
        if let Some((_, f)) = best {
            foe = Some(f);
        }
        let (mut heard, mut danger) = (c.heard, c.danger);
        for s in self
            .sounds
            .iter()
            .filter(|s| s.when > c.thought - 0.001 && s.from != Some(me))
        {
            let gap = s.at.distance(c.at);
            if gap > s.reach || gap > s.reach * 0.5 && !ground.sees(eye, s.at + Vec3::Y * 1.5) {
                continue;
            }
            let friend = s.from.is_some_and(|f| self.all[f as usize].side == c.side);
            match s.noise {
                Noise::Alarm(who) if friend => {
                    if foe.is_none_or(|f| !f.seen_now && f.sure < 0.9) {
                        foe = Some(Foe {
                            who,
                            at: s.at,
                            when: now,
                            sure: 0.9,
                            seen_now: false,
                        });
                    }
                }
                Noise::Steps if friend => {}
                Noise::Steps | Noise::Alarm(_) => heard = Some((s.at, now)),
                Noise::Bang | Noise::Scream => {
                    heard = Some((s.at, now));
                    danger = Some((s.at, now));
                }
            }
        }
        // A hit tells roughly where it came from.
        if c.hurt_at > c.thought && foe.is_none() {
            let mut near: Option<(f32, Who, Vec3)> = None;
            self.around(c.at, 60.0, |who, o| {
                let gap = o.at.distance(c.at);
                if self.against(c.side, o.side) && near.is_none_or(|n| gap < n.0) {
                    near = Some((gap, who, o.at));
                }
            });
            foe = near.map(|(_, who, at)| Foe {
                who,
                at,
                when: now,
                sure: 0.8,
                seen_now: false,
            });
            danger = danger.or(Some((c.at + c.face, now)));
        }
        // Certain things stay certain for a while, and glimpses fade fast.
        if let Some(f) = &mut foe
            && !f.seen_now
        {
            f.sure -= dt / if f.sure > 0.6 { c.memory } else { 6.0 };
        }
        let gone = |f: &Foe| {
            f.sure <= 0.0 || self.all[f.who as usize].health <= 0.0 && f.at.distance(c.at) < 30.0
        };
        let sure = |f: Option<Foe>| f.is_some_and(|f| f.sure >= 0.6);
        let met = !sure(c.foe) && sure(foe);
        let won = sure(c.foe) && foe.is_some_and(|f| f.sure > 0.0 && gone(&f));
        foe = foe.filter(|f| !gone(f));
        heard = heard.filter(|h| now - h.1 < 20.0);
        danger = danger.filter(|d| now - d.1 < 25.0);
        let c = &mut self.all[me as usize];
        (c.foe, c.heard, c.danger, c.thought) = (foe, heard, danger, now);
        if met {
            c.met_at = now;
        }
        if won {
            c.won_at = now;
        }
    }

    fn think(&mut self, me: Who, ground: &impl Ground) {
        self.sense(me, ground);
        let now = self.now;
        if let Some(m) = self.all[me as usize].meeting {
            let expired = m.expired(now);
            let broken = self.threatened_or_hurt(&self.all[me as usize])
                || self.threatened_or_hurt(&self.all[m.with as usize])
                || self.against(self.all[me as usize].side, self.all[m.with as usize].side);
            if expired || broken {
                self.end_meeting(me);
            } else {
                let order = self.meeting_order(me, m);
                self.all[me as usize].order = order;
                return;
            }
        }
        let using = self.all[me as usize].life.as_ref().and_then(|l| l.using);
        if using.is_some_and(|u| {
            u.there
                .is_some_and(|t| now - t >= f64::from(self.things.thing(u.thing).seconds))
        }) {
            self.used(me, 0.5);
        }
        let drawn = self.drawn(me);
        let c = &self.all[me as usize];
        let role = minds(c.role);
        let (f, t) = (&role.facts, &role.tasks);
        let gap = c.foe.map_or(f32::INFINITY, |f| f.at.distance(c.at));
        let mut friends = 0;
        let mut unaware = 0;
        self.around(c.at, 30.0, |who, o| {
            if who != me && o.side == c.side && matches!(o.role, Role::Fighter | Role::Companion) {
                friends += 1;
                unaware += usize::from(o.foe.is_none());
            }
        });
        // Asks for a turn only when it could use one.
        let fights = matches!(c.role, Role::Fighter | Role::Companion | Role::Hunter);
        let turn = match c.foe {
            Some(foe) if fights && foe.seen_now && gap < c.range.max(c.reach * 4.0) => {
                let wants = if gap < c.reach * 4.0 {
                    CombatRoleToken::MeleeEngage
                } else {
                    CombatRoleToken::SuppressRanged
                };
                let (m, k, s) = self.at_once.unwrap_or((2, 1, 3));
                let pool = self
                    .turns
                    .entry(foe.who)
                    .or_insert_with(|| CombatAttackTokenPool::new(m, k, s).with_cooldown(0.8));
                pool.request_token(me, wants, gap, now as f32)
            }
            _ => {
                for p in self.turns.values_mut() {
                    if p.active_role(me).is_some() {
                        p.release_token(me, now as f32);
                    }
                }
                CombatRoleToken::HoldCover
            }
        };
        let pressed = now - c.hurt_at < 4.0;
        // It hears the shot and sees where the gun points.
        let shot_at = c.foe.filter(|f| f.seen_now).is_some_and(|f| {
            let o = &self.all[f.who as usize];
            let line = (c.at - o.at).with_y(0.0).normalize_or_zero();
            o.face.with_y(0.0).normalize_or_zero().dot(line) > 0.995
                && self
                    .sounds
                    .iter()
                    .any(|s| s.noise == Noise::Bang && s.from == Some(f.who) && now - s.when < 0.4)
        });
        let cover = if fights && c.foe.is_some() && (pressed || c.health < 0.5) {
            // Stays with a good spot.
            let threat = c.foe.map_or(c.at, |f| f.at + Vec3::Y * 1.6);
            c.cover
                .filter(|p| !ground.sees(*p + Vec3::Y * 0.9, threat))
                .or_else(|| ground.cover(c.at, threat))
        } else {
            None
        };
        let leader = c.leader.map(|l| (l, self.all[l as usize].at));
        let wish = self.plays(me, ground);
        let c = &mut self.all[me as usize];
        c.wish = wish;
        c.cover = cover;
        let b = &mut c.brain;
        let known = c.foe.is_some_and(|f| f.sure >= 0.6);
        b.set(f.known, u8::from(known).into());
        b.set(f.sure, c.foe.map_or(0.0, |f| f.sure));
        b.set(f.seen, u8::from(c.foe.is_some_and(|f| f.seen_now)).into());
        b.set(f.gap, gap.min(100.0));
        b.set(f.hurt, 1.0 - c.health);
        b.set(f.pressed, u8::from(pressed).into());
        b.set(f.bold, c.bold);
        b.set(f.alone, 1.0 / (1.0 + friends as f32));
        b.set(f.unaware, unaware as f32);
        b.set(
            f.heard,
            c.heard.map_or(0.0, |h| 1.0 - (now - h.1) as f32 / 20.0),
        );
        b.set(
            f.danger,
            c.danger.map_or(0.0, |d| {
                (1.0 - (now - d.1) as f32 / 25.0) * (1.0 - c.at.distance(d.0) / 90.0).max(0.2)
            }),
        );
        b.set(f.hunger, c.hunger);
        b.set(f.tired, 1.0 - c.stamina);
        let close = turn.is_offensive() && turn != CombatRoleToken::SuppressRanged;
        // With a gun or with bare hands; animals have no turn to wait for.
        let turns = c.range > 0.0 || matches!(c.role, Role::Fighter | Role::Companion);
        b.set(f.turn, u8::from(close && turns).into());
        b.set(f.shot_at, u8::from(shot_at || now - c.hurt_at < 0.5).into());
        b.set(f.astray, leader.map_or(0.0, |l| l.1.distance(c.at)));
        let in_reach = gap <= c.reach * 1.15;
        let can_shoot = c.range > 0.0 && gap <= c.range && !in_reach;
        b.watch(now, |_, _| {});
        let mut look = b.look(now);
        let target = c.foe.map_or(0, |f| f.who);
        look.offer(t.stroll, 0, &[]);
        look.offer(t.eat, 0, &[]);
        if c.heard.is_some() || c.foe.is_some() {
            look.offer(t.look_into, 0, &[]);
        }
        if c.foe.is_some() {
            look.offer(t.search, target, &[]);
            look.offer(t.chase, target, &[]);
            look.offer(t.circle, target, &[]);
            // Covering fire is no turn to strike.
            if turn.is_offensive() && turn != CombatRoleToken::SuppressRanged && in_reach {
                look.offer(t.strike, target, &[]);
            }
            if turn.is_offensive() && can_shoot {
                look.offer(t.shoot, target, &[]);
            }
            if c.dodge.is_some_and(|cost| c.stamina > cost + 0.1) {
                look.offer(t.dodge, target, &[]);
            }
            if cover.is_some() {
                look.offer(t.hide, 0, &[]);
            }
        }
        if known || c.danger.is_some() {
            look.offer(t.flee, 0, &[]);
            look.offer(t.call, 0, &[]);
        }
        if let Some((l, _)) = leader {
            look.offer(t.follow, l, &[]);
        }
        for d in &drawn {
            look.offer(t.make_use, d.thing.0, &[(f.draws, d.pull)]);
        }
        let choice = match &c.life {
            Some(l) if !drawn.is_empty() => look.choose_among(l.loose, (now * 60.0) as u32),
            _ => look.choose(),
        };
        let started = matches!(choice, Choice::Start(_));
        let what = c.brain.doing().map_or(0, |d| d.target);
        let doing = c.brain.doing().map(|d| d.task);
        if let Some(life) = c.life.as_mut() {
            let wants = (doing == Some(t.make_use)).then_some(ThingId(what));
            if let Some(u) = life.using.filter(|u| Some(u.thing) != wants) {
                self.things.leave(u.thing, me);
                life.using = None;
            }
            if let (Some(thing), None) = (wants, life.using) {
                life.using = self.things.take(thing, me, c.at).map(|(_, spot)| Using {
                    thing,
                    spot,
                    there: None,
                });
            }
            if let Some(u) = life.using.as_mut() {
                if u.there.is_none() && c.at.xz().distance(u.spot.xz()) < AT_SPOT {
                    u.there = Some(now);
                }
            }
        }
        // The round goes on by itself.
        if c.round.len() > 1 && c.at.xz().distance(c.round[c.leg % c.round.len()].xz()) < 1.5 {
            c.leg = (c.leg + 1) % c.round.len();
        }
        let post = c.round.get(c.leg).copied().unwrap_or(c.at);
        let away = c.foe.map(|f| f.at).or(c.danger.map(|d| d.0)).map(|from| {
            let out = (c.at - from).with_y(0.0).normalize_or(-c.face);
            c.at + out * 14.0
        });
        let place = |f: Option<Foe>| f.map(|f| f.at);
        let foe_at = place(c.foe);
        let turned = if me.is_multiple_of(2) { 1.0 } else { -1.0 };
        let mut order = match doing {
            Some(d) if d == t.look_into => {
                let to = c
                    .heard
                    .map(|h| h.0)
                    .filter(|_| c.foe.is_none_or(|f| f.sure < 0.3))
                    .or(foe_at);
                Order {
                    deed: Deed::LookInto,
                    go: to,
                    run: false,
                    face: to,
                    ..STAND
                }
            }
            Some(d) if d == t.search => {
                // Looks around the last known place in widening rounds.
                let since = c.foe.map_or(0.0, |f| (now - f.when) as f32);
                let turn = since * 0.7 + me as f32 * 2.4;
                let to = foe_at
                    .map(|p| p + Vec3::new(turn.cos(), 0.0, turn.sin()) * (since * 0.6).min(14.0));
                Order {
                    deed: Deed::Search,
                    go: to,
                    run: since < 4.0,
                    face: None,
                    ..STAND
                }
            }
            Some(d) if d == t.chase => Order {
                deed: Deed::Chase(target),
                go: foe_at,
                run: true,
                face: foe_at,
                ..STAND
            },
            Some(d) if d == t.circle => {
                let to = foe_at.map(|p| {
                    let out = (c.at - p).with_y(0.0).normalize_or(Vec3::X);
                    let keep = if c.range > 0.0 {
                        (c.range * 0.5).min(gap)
                    } else {
                        c.reach * 2.6
                    };
                    p + (out + Vec3::new(-out.z, 0.0, out.x) * 0.5 * turned).normalize() * keep
                });
                Order {
                    deed: Deed::Circle(target),
                    go: to,
                    run: false,
                    face: foe_at,
                    ..STAND
                }
            }
            Some(d) if d == t.strike => Order {
                deed: Deed::Strike(target),
                go: None,
                run: false,
                face: foe_at,
                ..STAND
            },
            Some(d) if d == t.shoot => Order {
                deed: Deed::Shoot(target),
                go: None,
                run: false,
                face: foe_at,
                ..STAND
            },
            Some(d) if d == t.dodge => {
                // Across the line of fire, towards cover if there is some.
                let out = foe_at.map_or(-c.face, |p| p - c.at).with_y(0.0);
                let across = Vec3::new(-out.z, 0.0, out.x).normalize_or(Vec3::X);
                let side = match c.cover {
                    Some(p) => (p - c.at).dot(across).signum(),
                    None if ((now * 0.4) as u32).is_multiple_of(2) => turned,
                    None => -turned,
                };
                Order {
                    deed: Deed::Dodge(target),
                    go: Some(c.at + across * side * 3.2),
                    run: true,
                    face: foe_at,
                    ..STAND
                }
            }
            Some(d) if d == t.hide => Order {
                deed: Deed::Hide,
                go: c.cover,
                run: true,
                face: foe_at,
                ..STAND
            },
            Some(d) if d == t.flee => Order {
                deed: Deed::Flee,
                go: away,
                run: true,
                face: None,
                ..STAND
            },
            Some(d) if d == t.call => Order {
                deed: Deed::Call,
                go: None,
                run: false,
                face: foe_at,
                ..STAND
            },
            Some(d) if d == t.follow => {
                let (l, at) = leader.unwrap_or((me, c.at));
                // Beside and behind, not on top.
                let gap = at.distance(c.at);
                let side = Vec3::new(turned * 1.6, 0.0, 0.0);
                Order {
                    deed: Deed::Follow(l),
                    go: (gap > 3.0).then_some(at + side),
                    run: gap > 9.0,
                    face: None,
                    ..STAND
                }
            }
            Some(d) if d == t.make_use => match c.life.as_ref().and_then(|l| l.using) {
                Some(u) => Order {
                    deed: Deed::Use(u.thing),
                    go: u.there.is_none().then_some(u.spot),
                    face: Some(self.things.thing(u.thing).at)
                        .filter(|p| u.there.is_some() && p.xz().distance(u.spot.xz()) > 0.01),
                    ..STAND
                },
                None => STAND,
            },
            Some(d) if d == t.eat => Order {
                deed: Deed::Eat,
                go: None,
                run: false,
                face: None,
                ..STAND
            },
            Some(d) if d == t.stroll && wish.is_some_and(|w| w.act != Act::Roam) => {
                let w = wish.unwrap_or_default();
                Order {
                    deed: Deed::Play(w.act),
                    go: w.go,
                    run: w.hurry,
                    face: w.face,
                    ..STAND
                }
            }
            Some(_) => Order {
                deed: Deed::Walk,
                go: (c.at.xz().distance(post.xz()) > 1.0).then_some(post),
                run: false,
                face: None,
                ..STAND
            },
            None => STAND,
        };
        if order.go.is_none() && order.deed == Deed::Walk {
            order.deed = if c.role == Role::Hunter {
                Deed::Rest
            } else {
                Deed::Stand
            };
        }
        // What it still needs its breath for.
        (order.sprint, order.spare) = match order.deed {
            Deed::Flee => (true, 0.0),
            Deed::Hide => (true, 0.1),
            Deed::Chase(_) => (gap > 9.0, 0.4 - 0.2 * c.bold),
            Deed::Search => (order.run && gap > 15.0, 0.5),
            Deed::Follow(_) => (order.run, 0.3),
            _ => (false, 0.3),
        };
        c.order = order;
        if started && order.deed == Deed::Call {
            let (at, side_foe) = (foe_at.unwrap_or(c.at), known.then_some(target));
            match side_foe {
                Some(foe) if fights => self.noise(Noise::Alarm(foe), at, 45.0, Some(me)),
                _ => {
                    let at = self.all[me as usize].at;
                    self.noise(Noise::Scream, at, 40.0, Some(me));
                }
            }
        }
    }

    /// What somebody would like to do out of curiosity or for fun.
    fn plays(&mut self, me: Who, ground: &impl Ground) -> Option<Wish> {
        self.all[me as usize].play.as_ref()?;
        let c = &self.all[me as usize];
        let eye = c.at + Vec3::Y * 1.5;
        let after = |o: &Character| {
            let w = o.wish.filter(|_| matches!(o.order.deed, Deed::Play(_)))?;
            w.to.map(|to| (w.act, to))
        };
        let mut busy: Vec<u32> = vec![];
        let mut sights: Vec<Sight> = vec![];
        self.around(c.at, 25.0, |who, o| {
            busy.extend(after(o).map(|a| a.1));
            if who == me || o.health <= 0.0 || !ground.sees(eye, o.at + Vec3::Y) {
                return;
            }
            let friend = o.side == c.side && o.play.is_some();
            let sort = if friend { Sort::Friend } else { Sort::Other };
            let to = (c.at - o.at).with_y(0.0).normalize_or_zero();
            let heeds = if friend {
                f32::from(u8::from(after(o) == Some((Act::Chase, me))))
            } else {
                ((o.face.normalize_or_zero().dot(to) - 0.8) * 5.0).clamp(0.0, 1.0)
            };
            sights.push(Sight {
                vel: o.velocity,
                heeds,
                ..Sight::new(who, sort, o.at, o.radius)
            });
        });
        let near = |s: &&Sight| s.at.distance(c.at) < 25.0 && ground.sees(eye, s.at);
        sights.extend(self.toys.iter().filter(near));
        for s in &mut sights {
            s.taken = busy.iter().filter(|id| **id == s.id).count().min(9) as u8;
        }
        let urgent = c.foe.is_some() || c.danger.is_some();
        let around = Around {
            fear: f32::from(u8::from(urgent)),
            ..Around::default()
        };
        let (now, at, face) = (self.now, c.at, c.face);
        let play = self.all[me as usize].play.as_mut()?;
        Some(play.step(now, at, face, &around, &sights))
    }

    /// What somebody does out of curiosity or for fun: whom it is about, and
    /// whether it pushes a toy just now. `None` when it does something else.
    #[must_use]
    pub fn wish(&self, who: Who) -> Option<Wish> {
        let c = &self.all[who as usize];
        c.wish.filter(|_| matches!(c.order.deed, Deed::Play(_)))
    }

    /// What draws somebody now and has room for them, strongest first. Nothing
    /// does while there is an enemy or a danger to think of.
    fn drawn(&self, me: Who) -> Vec<Drawn> {
        let c = &self.all[me as usize];
        let mut out = vec![];
        let Some(life) = c
            .life
            .as_ref()
            .filter(|_| c.foe.is_none() && c.danger.is_none())
        else {
            return out;
        };
        if self.things.is_empty() {
            return out;
        }
        self.things.pulls(
            c.at,
            self.hour,
            life.age,
            &life.needs,
            &life.taste,
            &mut out,
        );
        out.retain(|d| self.things.free(d.thing, me, c.at).is_some());
        out
    }

    /// Turns "go there" into a velocity that does not walk into anybody.
    fn steer(&mut self, me: Who, ground: &impl Ground, players: &[Vec3]) {
        let c = &self.all[me as usize];
        let Some(go) = c.order.go else {
            self.all[me as usize].velocity = Vec3::ZERO;
            return;
        };
        let next = c.via.unwrap_or_else(|| ground.way(c.at, go));
        let to = (next - c.at).with_y(0.0);
        let limp = if c.health < 0.35 { 0.7 } else { 1.0 };
        let speed = if c.order.run { c.run } else { c.walk } * limp;
        // Slows down over the last metre.
        let last = go.xz().distance(c.at.xz());
        let want = to.normalize_or_zero() * speed * (last / 1.0).min(1.0);
        let near = players.is_empty()
            || players
                .iter()
                .any(|p| p.distance_squared(c.at) < 60.0 * 60.0);
        let velocity = if near && want != Vec3::ZERO {
            let agent = |who: Who, o: &Character, prefers: Vec3| CrowdAgent {
                id: EntityId(u64::from(who)),
                position: o.at.xz(),
                velocity: o.velocity.xz(),
                preferred_velocity: prefers.xz(),
                radius: o.radius,
                max_speed: o.run,
            };
            let partner = c.meeting.map(|m| m.with);
            let mut crowd = vec![agent(me, c, want)];
            self.around(c.at, 5.0, |who, o| {
                if who != me && partner != Some(who) && (o.at.y - c.at.y).abs() < 2.0 {
                    crowd.push(agent(who, o, o.velocity));
                }
            });
            if crowd.len() > 1 {
                let v: Vec2 = CrowdAvoidance::new(CrowdConfig {
                    neighbor_dist: 5.0,
                    time_horizon: 1.2,
                    ..CrowdConfig::default()
                })
                .compute_agent_velocity(0, &crowd);
                Vec3::new(v.x, 0.0, v.y)
            } else {
                want
            }
        } else {
            want
        };
        self.all[me as usize].velocity = velocity;
    }
}

/// The mind of a role, with its facts and tasks at hand.
#[derive(Debug)]
struct RoleMind {
    mind: Arc<Mind>,
    facts: Facts,
    tasks: Tasks,
}

#[derive(Debug)]
struct Facts {
    known: FactId,
    sure: FactId,
    seen: FactId,
    gap: FactId,
    hurt: FactId,
    pressed: FactId,
    bold: FactId,
    alone: FactId,
    unaware: FactId,
    heard: FactId,
    danger: FactId,
    hunger: FactId,
    astray: FactId,
    tired: FactId,
    turn: FactId,
    shot_at: FactId,
    draws: FactId,
}

#[derive(Debug)]
struct Tasks {
    stroll: TaskId,
    eat: TaskId,
    look_into: TaskId,
    search: TaskId,
    chase: TaskId,
    circle: TaskId,
    strike: TaskId,
    shoot: TaskId,
    hide: TaskId,
    flee: TaskId,
    call: TaskId,
    follow: TaskId,
    dodge: TaskId,
    make_use: TaskId,
}

/// The mind behind a role, to read, change or save. Give a changed one back
/// with [`Cast::give_mind`].
pub fn mind_of(role: Role) -> Mind {
    (*minds(role).mind).clone()
}

impl Cast {
    /// Lets one character think with a changed mind. It must come from
    /// [`mind_of`] and keep its facts and tasks in place; weights and curves
    /// are free. Says what is wrong otherwise.
    pub fn give_mind(&mut self, who: Who, mind: Arc<Mind>) -> Result<(), Vec<String>> {
        let own = &minds(self.all[who as usize].role).mind;
        let mut faults = mind.faults();
        if own
            .facts
            .iter()
            .map(|f| &f.name)
            .ne(mind.facts.iter().map(|f| &f.name))
        {
            faults.push("the facts are not those of the role".into());
        }
        if own
            .tasks
            .iter()
            .map(|t| &t.name)
            .ne(mind.tasks.iter().map(|t| &t.name))
        {
            faults.push("the tasks are not those of the role".into());
        }
        if !faults.is_empty() {
            return Err(faults);
        }
        self.all[who as usize].brain.change_mind(mind);
        Ok(())
    }
}

fn minds(role: Role) -> &'static RoleMind {
    static ALL: OnceLock<[RoleMind; 6]> = OnceLock::new();
    &ALL.get_or_init(|| {
        [
            Role::Player,
            Role::Fighter,
            Role::Companion,
            Role::Bystander,
            Role::Prey,
            Role::Hunter,
        ]
        .map(grow)
    })[role as usize]
}

fn grow(role: Role) -> RoleMind {
    let mut m = Mind::new(match role {
        Role::Player => "player",
        Role::Fighter => "fighter",
        Role::Companion => "companion",
        Role::Bystander => "bystander",
        Role::Prey => "prey",
        Role::Hunter => "hunter",
    });
    let f = Facts {
        known: m.fact("knows an enemy"),
        sure: m.fact("how sure"),
        seen: m.fact("sees an enemy"),
        gap: m.scaled("distance", 0.0, 40.0),
        hurt: m.fact("hurt"),
        pressed: m.fact("under attack"),
        bold: m.fact("bold"),
        alone: m.fact("alone"),
        unaware: m.scaled("friends who do not know", 0.0, 1.0),
        heard: m.fact("heard something"),
        danger: m.fact("danger"),
        hunger: m.fact("hungry"),
        astray: m.scaled("far from the leader", 0.0, 20.0),
        tired: m.fact("out of breath"),
        turn: m.fact("its turn to strike"),
        shot_at: m.fact("shot at"),
        draws: m.fact("how much it draws"),
    };
    let (line, less) = (|| Curve::LINE, || Curve::LESS);
    let brave = matches!(role, Role::Fighter | Role::Companion);
    let hunts = role == Role::Hunter;
    // Only the hungry hunt.
    let will = |t: Task| {
        if hunts {
            t.gate(f.hunger, Curve::Rise { from: 0.3, to: 0.6 })
        } else if brave {
            t
        } else {
            t.weight(0.0)
        }
    };
    let flee = Task::new("flee").holds(0.25);
    let flee = match role {
        Role::Fighter | Role::Companion => flee
            .pull(1.7, f.hurt, Curve::Power(2.0))
            .pull(0.25, f.alone, line())
            .pull(-0.55, f.bold, line())
            .gate(f.known, line()),
        Role::Hunter => flee.pull(2.2, f.hurt, line()).gate(f.known, line()),
        Role::Bystander => flee
            .pull(1.1, f.danger, Curve::Power(0.5))
            .pull(1.2, f.known, line())
            .pull(-0.2, f.bold, line()),
        _ => flee.pull(1.6, f.known, line()).pull(0.9, f.danger, line()),
    };
    let call = if brave {
        // Tells the others once, then fights.
        Task::new("call")
            .base(1.25)
            .gate(f.known, line())
            .gate(f.unaware, line())
            .to_the_end()
            .step("shout", Some(0.8))
            .tiring(1.0, 1, 20.0)
    } else if role == Role::Bystander {
        Task::new("call")
            .pull(1.6, f.danger, Curve::Power(0.5))
            .pull(1.7, f.known, line())
            .to_the_end()
            .step("scream", Some(0.9))
            .tiring(1.0, 1, 15.0)
    } else {
        Task::new("call").weight(0.0)
    };
    let t = Tasks {
        stroll: m.task(Task::new("stroll").base(0.2)),
        eat: m.task(if matches!(role, Role::Prey) {
            Task::new("eat").pull(0.5, f.hunger, line())
        } else {
            Task::new("eat").weight(0.0)
        }),
        look_into: m.task(match role {
            Role::Prey => Task::new("look into").weight(0.0),
            // Curiosity needs some courage.
            Role::Bystander => Task::new("look into")
                .pull(0.5, f.heard, line())
                .pull(-0.4, f.danger, line())
                .gate(
                    f.bold,
                    Curve::Step {
                        at: 0.7,
                        low: 0.0,
                        high: 1.0,
                    },
                ),
            _ => Task::new("look into")
                .pull(0.6, f.heard, Curve::Power(0.5))
                .pull(0.6, f.sure, Curve::Power(0.5))
                .gate(f.known, less()),
        }),
        search: m.task(will(
            Task::new("search")
                .base(0.72)
                .gate(f.known, line())
                .gate(f.seen, less()),
        )),
        chase: m.task(will(
            Task::new("chase")
                .base(0.55)
                .pull(0.3, f.gap, Curve::Power(0.5))
                .pull(0.1, f.bold, line())
                .pull(0.3, f.turn, line())
                // Hangs back to breathe, though not at once.
                .pull(-0.45, f.tired, Curve::Power(2.0))
                .gate(f.known, line())
                .gate(f.seen, line()),
        )),
        circle: m.task(if brave {
            Task::new("circle")
                .base(0.72)
                .gate(f.seen, line())
                .gate(f.known, line())
                .gate(
                    f.gap,
                    Curve::Step {
                        at: 0.3,
                        low: 1.0,
                        high: 0.6,
                    },
                )
        } else {
            Task::new("circle").weight(0.0)
        }),
        strike: m.task(will(
            Task::new("strike")
                .base(1.1)
                .gate(f.seen, line())
                .gate(f.known, line())
                .to_the_end()
                .step("blow", Some(0.9))
                .priority(2),
        )),
        shoot: m.task(if brave {
            Task::new("shoot")
                .base(0.95)
                .pull(-0.2, f.gap, line())
                .gate(f.seen, line())
                .gate(f.known, line())
                .step("burst", Some(1.4))
                .tiring(0.15, 0, 3.0)
                .priority(1)
        } else {
            Task::new("shoot").weight(0.0)
        }),
        hide: m.task(if brave {
            Task::new("hide")
                .pull(0.75, f.pressed, line())
                .pull(0.8, f.hurt, line())
                .pull(-0.25, f.bold, line())
                .holds(0.2)
        } else {
            Task::new("hide").weight(0.0)
        }),
        flee: m.task(flee),
        call: m.task(call),
        dodge: m.task(if brave {
            Task::new("dodge")
                .base(1.15)
                .pull(-0.6, f.tired, line())
                .pull(-0.2, f.bold, line())
                .gate(f.shot_at, line())
                .to_the_end()
                .step("roll", Some(0.9))
                .tiring(0.5, 1, 5.0)
                .priority(2)
        } else {
            Task::new("dodge").weight(0.0)
        }),
        follow: m.task(if role == Role::Companion {
            Task::new("follow")
                .base(0.3)
                .pull(1.0, f.astray, Curve::Power(3.0))
        } else {
            Task::new("follow").weight(0.0)
        }),
        make_use: m.task(match role {
            // Finishes the glass before it goes to the next thing.
            Role::Bystander => Task::new("use something")
                .pull(1.0, f.draws, line())
                .holds(0.3),
            // Not at the cost of losing the leader.
            Role::Companion => Task::new("use something")
                .pull(0.8, f.draws, line())
                .pull(-0.6, f.astray, line())
                .holds(0.2),
            _ => Task::new("use something").weight(0.0),
        }),
    };
    m.watch(Watch {
        name: "afraid".into(),
        when: vec![(f.danger, Is::Above(0.3))],
        every: None,
        rethink: true,
    });
    RoleMind {
        mind: Arc::new(m),
        facts: f,
        tasks: t,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idle_bystander(at: Vec3, side: u8) -> Character {
        Character::new(Role::Bystander, side, at).living(Life::new(28.0, vec![0.0, 0.0, 0.0]))
    }

    #[test]
    fn pair_meet_validates_spacing_facing_and_rejects_invalid_pairs() {
        let mut cast = Cast::new();
        cast.enemies(1, 2);
        let a = cast.add(idle_bystander(Vec3::ZERO, 1));
        let b = cast.add(idle_bystander(Vec3::new(3.0, 0.0, 0.0), 1));
        let foe = cast.add(idle_bystander(Vec3::new(1.0, 0.0, 0.0), 2));

        assert!(!cast.pair_meet(a, a, Social::Wave, 4.0));
        assert!(!cast.pair_meet(a, 99, Social::Wave, 4.0));
        assert!(!cast.pair_meet(a, foe, Social::Talk, 4.0));
        assert!(!cast.pair_meet(a, b, Social::Talk, 0.0));

        // Hurt character is rejected.
        cast.get_mut(b).health = 0.4;
        assert!(!cast.pair_meet(a, b, Social::Hug, 4.0));
        cast.get_mut(b).health = 1.0;

        // Remove the enemy before testing unobstructed social spacing and facing.
        cast.get_mut(foe).health = 0.0;

        // Test every Social kind's target spacing and facing.
        for kind in [
            Social::Wave,
            Social::Handshake,
            Social::Hug,
            Social::HoldHands,
            Social::Talk,
            Social::Argue,
        ] {
            cast.get_mut(a).at = Vec3::new(0.0, 0.0, 0.0);
            cast.get_mut(b).at = Vec3::new(3.0, 0.0, 0.0);
            assert!(cast.pair_meet(a, b, kind, 8.0));
            assert_eq!(cast.order(a).deed, Deed::Meet(b, kind));
            assert_eq!(cast.order(b).deed, Deed::Meet(a, kind));
            let feel = cast.feels(a);
            if kind == Social::Argue {
                assert!(feel.angry >= 0.54, "{kind:?}: {feel:?}");
            } else {
                assert!(feel.happy >= 0.34, "{kind:?}: {feel:?}");
            }
            for _ in 0..180 {
                cast.step(1.0 / 60.0, &Open);
                cast.carry(1.0 / 60.0);
            }
            let dist = cast.get(a).at.xz().distance(cast.get(b).at.xz());
            assert!(
                (dist - kind.spacing()).abs() < 0.25,
                "{kind:?}: dist={dist:.3}, expected={:.3}",
                kind.spacing()
            );
            let dir_ab = (cast.get(b).at - cast.get(a).at).with_y(0.0).normalize();
            assert!(cast.get(a).face.with_y(0.0).normalize().dot(dir_ab) > 0.9);
            assert!(cast.get(b).face.with_y(0.0).normalize().dot(-dir_ab) > 0.9);
        }
    }

    #[test]
    fn opportunistic_bystander_greeting_and_threat_cancellation() {
        let mut cast = Cast::new();
        cast.enemies(1, 2);
        let a = cast.add(idle_bystander(Vec3::new(0.0, 0.0, 0.0), 1));
        let b = cast.add(idle_bystander(Vec3::new(2.2, 0.0, 0.0), 1));
        let mut met = None;
        for _ in 0..1200 {
            cast.step(1.0 / 60.0, &Open);
            cast.carry(1.0 / 60.0);
            if let Deed::Meet(with, kind) = cast.order(a).deed {
                assert_eq!(with, b);
                assert_eq!(cast.order(b).deed, Deed::Meet(a, kind));
                assert_ne!(kind, Social::Argue);
                met = Some(kind);
                break;
            }
        }
        assert!(met.is_some(), "idle bystanders should opportunistically meet");

        // Threat (bang) cancels BOTH partners immediately on the next step/think!
        cast.noise(Noise::Bang, Vec3::new(1.0, 0.0, 2.0), 40.0, None);
        for _ in 0..20 {
            cast.step(1.0 / 60.0, &Open);
            cast.carry(1.0 / 60.0);
        }
        assert!(!matches!(cast.order(a).deed, Deed::Meet(_, _)), "{:?}", cast.order(a).deed);
        assert!(!matches!(cast.order(b).deed, Deed::Meet(_, _)), "{:?}", cast.order(b).deed);

        // Also verify immediate cancellation when one partner takes damage.
        cast.get_mut(a).danger = None;
        cast.get_mut(b).danger = None;
        assert!(cast.pair_meet(a, b, Social::Talk, 8.0));
        cast.get_mut(a).health = 0.7;
        cast.step(1.0 / 60.0, &Open);
        assert!(!matches!(cast.order(a).deed, Deed::Meet(_, _)));
        assert!(!matches!(cast.order(b).deed, Deed::Meet(_, _)));
    }

    #[test]
    fn approach_time_does_not_eat_social_duration() {
        let mut cast = Cast::new();
        let a = cast.add(idle_bystander(Vec3::new(0.0, 0.0, 0.0), 1));
        let b = cast.add(idle_bystander(Vec3::new(5.5, 0.0, 0.0), 1));
        assert!(cast.pair_meet(a, b, Social::Handshake, 3.0));

        // Simulate 4.5 s of walking (> 3.0 s social duration) before arrival.
        for _ in 0..270 {
            cast.step(1.0 / 60.0, &Open);
        }
        assert_eq!(cast.order(a).deed, Deed::Meet(b, Social::Handshake));
        assert_eq!(cast.order(b).deed, Deed::Meet(a, Social::Handshake));

        // Once both partners arrive, the full 3.0 s interaction window starts.
        assert!(cast.begin_meeting(a));
        for _ in 0..174 {
            cast.step(1.0 / 60.0, &Open);
        }
        assert_eq!(cast.order(a).deed, Deed::Meet(b, Social::Handshake));
        assert_eq!(cast.order(b).deed, Deed::Meet(a, Social::Handshake));
        for _ in 0..12 {
            cast.step(1.0 / 60.0, &Open);
        }
        assert!(!matches!(cast.order(a).deed, Deed::Meet(_, _)));
        assert!(!matches!(cast.order(b).deed, Deed::Meet(_, _)));

        // If partners never arrive, the approach timeout cleans both up.
        cast.get_mut(a).social_cool = 0.0;
        cast.get_mut(b).social_cool = 0.0;
        assert!(cast.pair_meet(a, b, Social::Wave, 3.0));
        for _ in 0..1205 {
            cast.step(1.0 / 60.0, &Open);
        }
        assert!(!matches!(cast.order(a).deed, Deed::Meet(_, _)));
        assert!(!matches!(cast.order(b).deed, Deed::Meet(_, _)));
    }
}

#[cfg(test)]
mod wave6_tests {
    use super::*;

    #[test]
    fn around_guards_non_finite_and_extreme_radius() {
        let mut cast = Cast::new();
        let a = cast.add(Character::new(Role::Bystander, 1, Vec3::ZERO));
        cast.step(1.0 / 60.0, &Open);

        assert_eq!(square(Vec3::NAN), (0, 0));
        assert_eq!(square(Vec3::INFINITY), (0, 0));
        assert_eq!(square(Vec3::NEG_INFINITY), (0, 0));
        assert_eq!(
            square(Vec3::new(f32::MAX, 0.0, f32::MIN)),
            (i32::MAX, i32::MIN)
        );

        let mut seen = Vec::new();
        for (at, radius) in [
            (Vec3::NAN, 5.0),
            (Vec3::INFINITY, 5.0),
            (Vec3::NEG_INFINITY, 5.0),
            (Vec3::ZERO, f32::NAN),
            (Vec3::ZERO, f32::INFINITY),
            (Vec3::ZERO, f32::NEG_INFINITY),
            (Vec3::ZERO, -1.0),
            (Vec3::ZERO, f32::MAX),
            (Vec3::ZERO, MAX_AROUND_RADIUS + 1.0),
        ] {
            cast.around(at, radius, |who, _| seen.push(who));
        }
        assert!(
            seen.is_empty(),
            "invalid queries must return empty: {seen:?}"
        );

        cast.around(Vec3::ZERO, 5.0, |who, _| seen.push(who));
        assert_eq!(seen, vec![a]);
    }

    #[test]
    fn corrupted_meeting_partner_does_not_panic() {
        let mut cast = Cast::new();
        let a = cast.add(Character::new(Role::Bystander, 1, Vec3::ZERO));
        cast.all[a as usize].meeting = Some(Meeting {
            with: 9999,
            kind: Social::Talk,
            duration: 5.0,
            approach_until: 100.0,
            until: None,
            at: Vec3::ZERO,
        });
        cast.step(1.0 / 60.0, &Open);
        assert!(cast.all[a as usize].meeting.is_none());
        assert!(!matches!(cast.order(a).deed, Deed::Meet(_, _)));
    }

    #[test]
    fn grid_dirty_skips_stationary_rebuild_and_matches_oracle() {
        let mut cast = Cast::new();
        let a = cast.add(Character::new(Role::Bystander, 1, Vec3::ZERO));
        let b = cast.add(Character::new(
            Role::Bystander,
            1,
            Vec3::new(15.5, 0.0, 0.0),
        ));
        let c = cast.add(Character::new(
            Role::Bystander,
            1,
            Vec3::new(32.0, 0.0, 0.0),
        ));
        assert!(cast.grid_dirty);
        cast.step(1.0 / 60.0, &Open);
        assert!(!cast.grid_dirty);

        let expected_initial = vec![
            (square(cast.get(a).at), a),
            (square(cast.get(b).at), b),
            (square(cast.get(c).at), c),
        ];
        assert_eq!(cast.grid, expected_initial);

        let grid_ptr = cast.grid.as_ptr();
        cast.carry(1.0 / 60.0);
        assert!(!cast.grid_dirty);
        cast.step(1.0 / 60.0, &Open);
        assert!(!cast.grid_dirty);
        assert_eq!(cast.grid.as_ptr(), grid_ptr);
        assert_eq!(cast.grid, expected_initial);

        cast.all[b as usize].velocity = Vec3::new(1.0, 0.0, 0.0);
        cast.carry(0.2);
        assert_eq!(square(cast.get(b).at), (0, 0));
        assert!(!cast.grid_dirty);

        cast.carry(1.0);
        assert_eq!(square(cast.get(b).at), (1, 0));
        assert!(cast.grid_dirty);
        cast.step(1.0 / 60.0, &Open);
        assert!(!cast.grid_dirty);

        let mut oracle: Vec<((i32, i32), Who)> = cast
            .all
            .iter()
            .enumerate()
            .filter(|(_, ch)| ch.health > 0.0)
            .map(|(i, ch)| (square(ch.at), i as Who))
            .collect();
        oracle.sort_unstable();
        assert_eq!(cast.grid, oracle);
    }

    #[test]
    fn players_buf_reuses_allocation_across_steps() {
        let mut cast = Cast::new();
        let p = cast.add(Character::new(Role::Player, 2, Vec3::new(1.0, 0.0, 2.0)));
        let _npc = cast.add(Character::new(Role::Bystander, 1, Vec3::ZERO));
        cast.step(1.0 / 60.0, &Open);
        let first_ptr = cast.players_buf.as_ptr();
        let first_cap = cast.players_buf.capacity();
        assert!(first_cap >= 1);
        for i in 0..10 {
            cast.get_mut(p).at = Vec3::new(i as f32, 0.0, 2.0);
            cast.step(1.0 / 60.0, &Open);
            assert_eq!(cast.players_buf.as_ptr(), first_ptr);
            assert_eq!(cast.players_buf.capacity(), first_cap);
            assert_eq!(cast.players_buf.len(), 1);
            assert_eq!(cast.players_buf[0], Vec3::new(i as f32, 0.0, 2.0));
        }
    }
}
