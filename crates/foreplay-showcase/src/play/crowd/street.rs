//! What the passers-by do about the player on foot.
//!
//! Eris decides ([`foreplay_eris::living::encounter`]): the same nature, memories and gossip as the
//! rest of their day. Here are only the senses and the bodies. Who has the gun in view and turns
//! that way sees it, at whom it points knows it, and who walks alone with somebody at their heels
//! notices in the end. Then they stand and stare with their hands off everything, run for it, walk
//! off to the police, or stop and say what they think.
//!
//! A gun is out while it is raised, and a moment after: how the player carries it otherwise
//! frightens nobody in this town. A shot is heard all over the square.

use super::*;
use bevy_math::Vec3Swizzles;
use super::blows::Duel;
use crate::play::combat::enemies::EnemyAct;
use foreplay_eris::living::encounter::Does;

/// How far off somebody makes out a gun (m).
const SEES: f32 = 22.0;
/// A shot is heard, and known for what it is, from here (m).
const HEARS: f32 = 60.0;
/// They have it in view this long before they know what it is, and a little longer from afar (s).
const TAKES_IN: f32 = 0.25;
/// After the gun was lowered, nobody thinks it gone at once (s).
const LOWERED: f32 = 4.0;
/// It points at whoever is this close to the line (m).
const BESIDE: f32 = 0.55;
/// Somebody it points at for this long is being threatened (s).
const POINTED: f32 = 0.6;
/// Running for their life (m/s).
const RUN: f32 = 4.4;
/// In a hurry to the police (m/s).
const HURRY: f32 = 2.3;
/// Far enough (m).
const SAFE: f32 = 38.0;
/// The player hears what somebody says from here (m).
const EARSHOT: f32 = 14.0;
/// An officer after the player (m/s): slower than who sprints, faster than who jogs. GUESS.
const CHASE: f32 = 5.3;
/// Known for who they are after this long in an officer's view (s).
const KNOWS: f32 = 0.5;
/// Once after them, an officer sees the player from here (m).
const KEEPS_SIGHT: f32 = 45.0;
/// Out of an officer's sight for this long, the player has got away (s).
const SHAKES_OFF: f32 = 12.0;
/// Near enough to lay hands on somebody (m), who is slower than this (m/s), for this long (s).
const ARM: f32 = 1.7;
const STANDS: f32 = 1.4;
const CUFFS: f32 = 1.1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Body {
    /// Stands and faces the player.
    Holds,
    /// Away from the player, as fast as they can.
    Runs,
    /// Where they want to go, but quickly.
    Hurries,
    /// After the player, to take them in.
    Chases,
}

#[derive(Debug, Clone, Copy)]
struct Busy {
    body: Body,
    /// Seconds left of it.
    left: f32,
    feels: Feels,
    /// They stay like this while a gun is on them.
    held: bool,
    /// First out of its way, then this.
    then: Option<Body>,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Senses {
    /// How long they have had the gun in view (s).
    sight: f32,
    /// They know of the gun that is out.
    knows: bool,
    /// How long it has pointed at them (s), and that they have done something about it.
    pointed: f32,
    threatened: bool,
    /// The player has been behind them this long since Eris was last told (s), and how far (m).
    behind: (f32, f32),
    /// They want to hit the player as soon as they are on their feet, or to shoot (`true`).
    pub(super) squares: Option<bool>,
    /// An officer has had the player in view this long (s), and has been at their arm this long.
    spots: f32,
    cuffs: f32,
}

/// Somebody said something to the player.
#[derive(Debug, Clone, PartialEq)]
pub struct Said {
    pub who: usize,
    pub name: String,
    pub words: String,
    pub does: Does,
    /// It is heard, too, and not only to be read.
    pub aloud: bool,
}

/// The player among the passers-by.
#[derive(Default)]
pub struct Street {
    /// Which way the gun in the player's hand points while it is raised.
    pub gun: Option<Vec3>,
    /// The player has just fired it.
    pub bang: bool,
    /// What was said since the game last looked, the newest last.
    pub said: Vec<Said>,
    /// What those who fight the player did since the game last looked.
    pub acts: Vec<EnemyAct>,
    /// Who has just arrested the player.
    pub taken: Option<usize>,
    /// Something about the police that the player should know.
    pub news: Option<&'static str>,
    wanted: bool,
    /// Where an officer last saw the player.
    trace: Option<Vec3>,
    pub(super) duels: Vec<Duel>,
    out: f32,
    pub(super) senses: Vec<Senses>,
    busy: Vec<Option<Busy>>,
    pub(super) was: Option<Vec3>,
    /// How the player moves (m/s).
    pub(super) going: Vec3,
}

impl Street {
    pub(super) fn body(&self, i: usize) -> Option<Body> {
        self.busy.get(i).copied().flatten().map(|b| b.body)
    }

    /// How fast walker `i` goes instead of their own pace.
    pub(super) fn haste(&self, i: usize) -> Option<f32> {
        match self.body(i)? {
            Body::Runs => Some(RUN),
            Body::Hurries => Some(HURRY),
            Body::Chases => Some(CHASE),
            Body::Holds => None,
        }
    }

    pub(super) fn busy_off(&mut self, i: usize) {
        if let Some(b) = self.busy.get_mut(i) {
            *b = None;
        }
    }

    /// What walker `i` does once a fight with the player is over.
    pub(super) fn after(&mut self, i: usize, body: Body) {
        if let Some(b) = self.busy.get_mut(i) {
            *b = body_for(if body == Body::Runs { Does::Flees } else { Does::Warns });
        }
    }

    pub(super) fn feels(&self, i: usize) -> Option<Feels> {
        self.busy.get(i).copied().flatten().map(|b| b.feels)
    }
}

/// How long they do it, with which face, and whether a gun keeps them at it.
fn body_for(does: Does) -> Option<Busy> {
    let busy = |body, left, feels, held| Some(Busy { body, left, feels, held, then: None });
    let glad = Feels { happy: 0.7, ..Feels::CALM };
    let cross = Feels { angry: 0.85, ..Feels::CALM };
    let scared = Feels { afraid: 0.95, surprised: 0.4, ..Feels::CALM };
    match does {
        Does::Greets | Does::Laughs => busy(Body::Holds, 2.6, glad, false),
        Does::Settles => busy(Body::Holds, 2.0, Feels::CALM, false),
        Does::Warns | Does::Swears | Does::Refuses => busy(Body::Holds, 4.5, cross, true),
        // For as long as they have not lost them.
        Does::Stops => busy(Body::Chases, SHAKES_OFF, cross, false),
        // Until they are on their feet and at it ([`super::blows`]).
        Does::Fights | Does::Shoots => busy(Body::Holds, 5.0, cross, true),
        Does::Freezes | Does::Complies | Does::Alarms => busy(Body::Holds, 5.0, scared, true),
        Does::Flees => busy(Body::Runs, 9.0, scared, false),
        Does::TellsPolice => busy(Body::Hurries, 40.0, Feels { afraid: 0.6, ..Feels::CALM }, false),
        Does::Brushes | Does::PassesBy => None,
    }
}

impl Crowd {
    /// Who the player at `at` can walk up to and say hello: somebody of the living town.
    pub fn passer_by(&self, at: Vec3) -> Option<usize> {
        self.lives.as_ref()?;
        let far = |i: usize| self.walkers[i].pos.distance(at);
        (0..self.walkers.len())
            .filter(|&i| {
                far(i) < 2.2 && self.is_about(i) && self.street.body(i).is_none() && !self.voices[i].talks() && !self.meetings.iter().any(|m| m.active() && m.who.contains(&i))
            })
            .min_by(|a, b| far(*a).total_cmp(&far(*b)))
    }

    /// The player says hello to walker `i`, who makes of it what they like.
    pub fn hello(&mut self, i: usize) {
        if let Some(l) = &mut self.lives {
            let id = l.who[i];
            l.world.player_greets(id);
            self.acts_on_it();
        }
    }

    /// Out in the street on their own feet.
    pub(super) fn is_about(&self, i: usize) -> bool {
        let w = &self.walkers[i];
        w.inside.is_none() && w.bed.is_none() && w.lies.is_none() && w.aim != Some(Aim::Taken) && !self.fighting(i) && !self.is_down(i)
    }

    /// The senses of the walkers, once a step.
    pub(super) fn street_on(&mut self, dt: f32, world: &dyn WorldQuery) {
        if self.lives.is_none() {
            return;
        }
        let n = self.walkers.len();
        self.street.senses.resize(n, Senses::default());
        self.street.busy.resize(n, None);
        let now = self.stands.clock as f32;
        let (gun, player) = (self.street.gun, self.player);
        self.street.out = if gun.is_some() && player.is_some() { LOWERED } else { (self.street.out - dt).max(0.0) };
        if self.street.out <= 0.0 && self.street.senses.iter().any(|s| s.knows || s.sight > 0.0) {
            for s in &mut self.street.senses {
                (s.sight, s.knows, s.pointed, s.threatened) = (0.0, false, 0.0, false);
            }
            if let Some(l) = &mut self.lives {
                l.world.puts_gun_away();
            }
        }
        let bang = std::mem::take(&mut self.street.bang);
        let was = std::mem::replace(&mut self.street.was, player);
        let Some(at) = player else {
            self.duels_on(dt, world);
            self.wears_off(dt);
            return;
        };
        let eye = at + Vec3::Y * 1.6;
        let going = was.map_or(Vec3::ZERO, |w| (at - w).with_y(0.0) / dt.max(1e-4));
        self.street.going = self.street.going.lerp(going.clamp_length_max(9.0), 0.2);
        for i in 0..n {
            if !self.is_about(i) {
                // Knocked off their feet they still mean what they were about to do.
                let staggers = self.is_down(i);
                self.street.senses[i] = Senses { squares: self.street.senses[i].squares.filter(|_| staggers), ..Senses::default() };
                if !staggers {
                    self.street.busy[i] = None;
                }
                continue;
            }
            let w = &self.walkers[i];
            let speed = w.speed;
            let (chest, face) = (w.pos + Vec3::Y * 1.2, Vec3::new(w.yaw.sin(), 0.0, w.yaw.cos()));
            let to = (at - w.pos).with_y(0.0);
            let far = to.length();
            let id = self.lives.as_ref().map_or(0, |l| l.who[i]);
            if bang && far < HEARS && !self.street.senses[i].knows {
                self.street.senses[i].knows = true;
                self.drops_all(i);
                if let Some(l) = &mut self.lives {
                    l.world.sees_gun(id);
                }
                continue;
            }
            if self.polices(i, at, dt, world) {
                continue;
            }
            if far > SEES {
                self.street.senses[i].behind = (0.0, 0.0);
                continue;
            }
            let ahead = far < 1.0 || to.dot(face) > -0.25 * far;
            // One look serves all that follows, and most steps need none.
            let clear = || super::super::combat::raycast::line_of_sight(world, eye, chest + Vec3::Y * 0.4, now);
            let s = self.street.senses[i];
            if let Some(gun) = gun {
                let along = (chest - eye).dot(gun);
                let on_them = along > 0.0 && (chest - eye - gun * along).length() < BESIDE.max(0.05 * along);
                if (ahead && !s.knows || on_them && s.knows && !s.threatened) && clear() {
                    let s = &mut self.street.senses[i];
                    if s.knows {
                        s.pointed += dt;
                    } else {
                        s.sight += dt;
                    }
                }
                let s = &mut self.street.senses[i];
                if !s.knows && s.sight > TAKES_IN + 0.02 * far {
                    s.knows = true;
                    self.drops_all(i);
                    if let Some(l) = &mut self.lives {
                        l.world.sees_gun(id);
                    }
                } else if s.pointed > POINTED && !s.threatened {
                    s.threatened = true;
                    self.drops_all(i);
                    if let Some(l) = &mut self.lives {
                        l.world.player_threatens(id);
                    }
                }
            }
            // At their heels: they walk, the player walks behind them the same way.
            let heels = self.street.busy[i].is_none() && !ahead && speed > 0.5 && far < 14.0 && going.length() > 0.5 && going.dot(face) > 0.6 * going.length();
            if heels && clear() {
                let s = &mut self.street.senses[i];
                s.behind.0 += dt;
                s.behind.1 += far * dt;
                if s.behind.0 >= 1.0 {
                    let (t, sum) = std::mem::take(&mut s.behind);
                    if let Some(l) = &mut self.lives {
                        let id = l.who[i];
                        l.world.trails(id, sum / t, t);
                    }
                }
            }
        }
        self.acts_on_it();
        self.duels_on(dt, world);
        self.wears_off(dt);
        let wanted = self.lives.as_ref().and_then(|l| l.world.sought()).is_some_and(|s| s.days > 0.0);
        if wanted != std::mem::replace(&mut self.street.wanted, wanted) {
            self.street.news = Some(if wanted { "The police are looking for you." } else { "The police aren't looking for you any more." });
        }
    }

    /// Walker `i`, if they are an officer on duty who knows the player for the one they look for:
    /// goes after them, takes them in, or loses them. True while they are at it.
    fn polices(&mut self, i: usize, at: Vec3, dt: f32, world: &dyn WorldQuery) -> bool {
        let (now, eye) = (self.stands.clock as f32, at + Vec3::Y * 1.6);
        let Some(l) = &mut self.lives else { return false };
        let id = l.who[i];
        let w = &self.walkers[i];
        let after = self.street.body(i) == Some(Body::Chases);
        let to = (at - w.pos).with_y(0.0);
        let far = to.length();
        let s = &mut self.street.senses[i];
        if !after && (far > SEES || self.street.busy[i].is_some() || !l.world.would_arrest(id)) {
            (s.spots, s.cuffs) = (0.0, 0.0);
            return false;
        }
        // Not up on a roof or down on the next terrace.
        let level = (at.y - w.pos.y).abs() < 1.8;
        let ahead = far < 3.0 || to.dot(Vec3::new(w.yaw.sin(), 0.0, w.yaw.cos())) > -0.25 * far;
        let sees = far < 1.0 && level || (ahead || after) && far < KEEPS_SIGHT && super::super::combat::raycast::line_of_sight(world, eye, w.pos + Vec3::Y * 1.6, now);
        if !after {
            s.spots = if sees { s.spots + dt } else { 0.0 };
            if s.spots < KNOWS {
                return false;
            }
            s.spots = 0.0;
            l.world.officer_sees(id);
            self.drops_all(i);
            // A second officer needs no words.
            self.street.busy[i] = body_for(Does::Stops);
            self.street.trace = Some(at);
            return true;
        }
        if sees {
            self.street.trace = Some(at);
            if let Some(b) = &mut self.street.busy[i] {
                b.left = SHAKES_OFF;
            }
        }
        let holds = sees && level && far < ARM && self.street.going.length() < STANDS && self.street.gun.is_none();
        s.cuffs = if holds { s.cuffs + dt } else { 0.0 };
        if s.cuffs > CUFFS && l.world.officer_catches(id) {
            self.street.taken = Some(i);
            (self.street.wanted, self.street.news) = (false, None);
            self.police_done();
        }
        true
    }

    /// The name of walker `i`, and where the door of the police station is, seen from inside.
    pub fn police(&self, i: usize, world: &dyn WorldQuery) -> Option<(String, (Vec3, f32))> {
        let l = self.lives.as_ref()?;
        let k = l.world.land.places.iter().position(|p| p.kind == foreplay_eris::living::land::PlaceKind::Police)?;
        let door = l.door(k as _);
        Some((l.world.name(l.who[i]).to_string(), (Vec3::new(door.at.x, self.nav.stand_height(world, door.at), door.at.y), wrap_pi(door.yaw + std::f32::consts::PI))))
    }

    /// No officer is after the player any more.
    fn police_done(&mut self) {
        for (i, b) in self.street.busy.iter_mut().enumerate() {
            if b.is_some_and(|b| b.body == Body::Chases) {
                *b = None;
                let w = &mut self.walkers[i];
                w.goal = None;
                w.route.clear();
            }
        }
        for s in &mut self.street.senses {
            (s.spots, s.cuffs) = (0.0, 0.0);
        }
    }

    /// Walker `i` is after the player: straight at them, or the way to where they were last seen.
    /// True while they are.
    pub(super) fn chases(&mut self, i: usize) -> bool {
        if self.street.body(i) != Some(Body::Chases) || self.walkers[i].sits() {
            return false;
        }
        let (Some(to), Some(lives)) = (self.street.trace, &self.lives) else { return false };
        let w = &mut self.walkers[i];
        w.linger = 0.0;
        let (here, to) = (w.pos.xz(), to.xz());
        let there = w.route.get(w.leg..).and_then(|r| r.last()).copied();
        if here.distance(to) < 14.0 && lives.paths.clear(here, to) {
            (w.route, w.leg, w.goal) = (vec![here, to], 1, None);
        } else if there.is_none_or(|p| p.distance(to) > 3.0) {
            (w.route, w.leg, w.goal, w.tries) = (way(Some(lives), &self.nav, here, to), 1, None, 0);
        }
        true
    }

    /// They stop what they were in the middle of with somebody else.
    fn drops_all(&mut self, i: usize) {
        self.cancel_meeting(i);
        if let Some(l) = &mut self.lives {
            l.lets_go(i, &mut self.stands);
        }
    }

    /// What Eris had them do goes into their bodies, and to the player's ear.
    pub(super) fn acts_on_it(&mut self) {
        let Some(l) = &mut self.lives else { return };
        let n = self.walkers.len();
        self.street.busy.resize(n, None);
        let (mut again, mut said) = (Vec::new(), Vec::new());
        for r in l.world.take_reactions() {
            let Some(i) = l.who.iter().position(|w| *w == r.who) else { continue };
            if self.walkers[i].inside.is_some() {
                continue;
            }
            if matches!(r.does, Does::Fights | Does::Shoots) {
                again.push((i, r.does == Does::Shoots));
            }
            if let Some(mut b) = body_for(r.does) {
                // The way to the police may lead past the gun: not before they are clear of it.
                if b.body == Body::Hurries && self.street.out > 0.0 {
                    b = Busy { body: Body::Runs, left: 4.0, then: Some(Body::Hurries), ..b };
                }
                self.street.busy[i] = Some(b);
                let w = &mut self.walkers[i];
                if b.body == Body::Runs && !w.sits() {
                    // Another way than the one they were on.
                    (w.linger, w.stuck) = (0.0, 0.0);
                    w.goal = None;
                    w.route.clear();
                }
            }
            let hears = self.player.is_some_and(|p| p.distance(self.walkers[i].pos) < EARSHOT);
            if hears && !r.says.is_empty() {
                said.push(Said { who: i, name: l.world.name(r.who).to_string(), words: r.says, does: r.does, aloud: false });
            }
        }
        for mut s in said {
            s.aloud = self.speaks(s.who, &s.words, s.does);
            self.street.said.push(s);
        }
        for (i, gun) in again {
            self.squares_up(i, gun);
        }
        let k = self.street.said.len().saturating_sub(8);
        self.street.said.drain(..k);
    }

    /// Walker `i` says `words` to the player in their own voice. False when nobody has recorded
    /// them.
    fn speaks(&mut self, i: usize, words: &str, does: Does) -> bool {
        let Some(cast) = &mut self.cast else { return false };
        let voice = self.voice_of[i].unwrap_or_else(|| {
            // GUESS: about 115 Hz for a man and 205 Hz for a woman, on the middle of what people speak at.
            let sex = self.people.get(i).and_then(|p| p.as_ref()).map_or(if i.is_multiple_of(2) { 0.2 } else { 0.8 }, |p| p.body.person.recipe.sex);
            let taken: Vec<usize> = self.voice_of.iter().flatten().copied().collect();
            cast.suits(205.0 * (115.0f32 / 205.0).powf(sex.clamp(0.0, 1.0)), &taken)
        });
        self.voice_of[i] = Some(voice);
        let Some(what) = cast.speaks(voice, words, self.walkers[i].rng) else { return false };
        let loud = matches!(does, Does::Flees | Does::Fights | Does::Shoots | Does::Stops | Does::TellsPolice | Does::Alarms);
        self.tells = Some(i);
        self.say_with_effort(i, what, When::Now, if loud { VoiceEffort::Shouting } else { VoiceEffort::Conversational })
    }

    fn wears_off(&mut self, dt: f32) {
        let out = self.street.out > 0.0;
        let mut lost = false;
        for i in 0..self.street.busy.len() {
            let Some(b) = &mut self.street.busy[i] else { continue };
            let w = &mut self.walkers[i];
            let far = self.player.map_or(f32::INFINITY, |p| p.distance(w.pos));
            // They have to get up first.
            if self.downs.iter().any(|d| d.who == i) || b.body == Body::Runs && w.sits() || b.held && out && far < SEES {
                continue;
            }
            b.left -= dt;
            let on = match b.body {
                // Not before there is some way in between, and not for ever.
                Body::Runs => b.left > 0.0 || b.then.is_none() && far < SAFE && b.left > -25.0,
                _ => b.left > 0.0,
            };
            if !on {
                if b.body == Body::Chases {
                    lost = true;
                }
                if matches!(b.body, Body::Runs | Body::Chases) {
                    // Home, or wherever they are going now, from here.
                    w.goal = None;
                    w.route.clear();
                }
                self.street.busy[i] = b.then.map(|body| Busy { body, left: 40.0, then: None, ..*b });
            }
        }
        if lost && !(0..self.street.busy.len()).any(|i| self.street.body(i) == Some(Body::Chases)) {
            if let Some(l) = &mut self.lives {
                l.world.player_got_away();
            }
        }
    }

    /// Walker `i` faces the player and stays where they are. True when that takes care of this step.
    pub(super) fn holds(&mut self, i: usize, dt: f32) -> bool {
        // At the player's arm there is nowhere left to go.
        let arrests = self.street.body(i) == Some(Body::Chases) && self.player.is_some_and(|p| p.distance(self.walkers[i].pos) < 1.15);
        if self.street.body(i) != Some(Body::Holds) && !arrests {
            return false;
        }
        let w = &mut self.walkers[i];
        if w.sits() || w.game.is_some() || matches!(w.aim, Some(Aim::Fights(..))) || self.couple.as_ref().is_some_and(|c| c.who.contains(&i)) {
            return false;
        }
        w.speed = (w.speed - 6.0 * dt).max(0.0);
        if let Some(at) = self.player {
            let to = at - w.pos;
            if to.x * to.x + to.z * to.z > 1e-4 {
                w.yaw = wrap_pi(w.yaw + wrap_pi(to.x.atan2(to.z) - w.yaw).clamp(-6.0 * dt, 6.0 * dt));
            }
        }
        true
    }

    /// Walker `i` runs for it: a way that leads off from the player, once they need one. True while
    /// they do, and nothing else is for them.
    pub(super) fn flees(&mut self, i: usize) -> bool {
        if self.street.body(i) != Some(Body::Runs) || self.walkers[i].sits() {
            return false;
        }
        let Some(from) = self.player else { return true };
        let from = from.xz();
        let (w, Some(lives)) = (&mut self.walkers[i], &self.lives) else { return false };
        w.linger = 0.0;
        if w.leg < w.route.len() {
            return true;
        }
        let here = w.pos.xz();
        let off = (here - from).normalize_or(Vec2::new(w.yaw.sin(), w.yaw.cos()));
        let mut best: Option<(f32, Vec<Vec2>)> = None;
        for k in 0..10 {
            let turn = [0.0, 0.35, -0.35, 0.8, -0.8, 1.3, -1.3, 0.0, 1.8, -1.8][k];
            let to = here + Vec2::from_angle(turn).rotate(off) * if k == 7 { 14.0 } else { 34.0 };
            let route = way(Some(lives), &self.nav, here, to);
            if route.len() < 2 {
                continue;
            }
            // How it goes over the first stretch counts most: nobody runs past the gun.
            let (mut near, mut gone, mut at) = (f32::INFINITY, 0.0, here);
            for &p in &route[1..] {
                let steps = (p.distance(at) / 1.5).ceil().max(1.0);
                for s in 1..=steps as usize {
                    near = near.min(at.lerp(p, s as f32 / steps).distance(from));
                }
                gone += p.distance(at);
                at = p;
            }
            let score = at.distance(from).min(45.0) + 3.0 * (near - here.distance(from)).min(0.0) - 0.15 * gone.max(0.0);
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, route));
            }
        }
        if let Some((_, route)) = best {
            (w.route, w.leg, w.goal, w.tries) = (route, 1, None, 0);
        }
        true
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::play::world::{test_layout, IslandWorld};

    const STEP: f32 = 1.0 / 60.0;

    pub(in crate::play::crowd) fn town(world: &dyn WorldQuery, hour: f32) -> Crowd {
        let mut c = Crowd::new(test_layout(), world, false);
        c.hour = hour;
        c.live_here(test_layout(), world);
        c
    }

    pub(in crate::play::crowd) fn step(c: &mut Crowd, world: &dyn WorldQuery) {
        c.hour = (c.hour + STEP / 150.0) % 24.0;
        let avoid: Vec<(Vec3, f32)> = c.player.map(|p| (p, 0.5)).into_iter().collect();
        c.step(STEP, world, &avoid);
    }

    /// Lives on until somebody walks in the open with room before them; where the player stands then.
    pub(in crate::play::crowd) fn somebody(c: &mut Crowd, world: &dyn WorldQuery, far: f32) -> (usize, Vec3) {
        for _ in 0..(900 * 60) {
            step(c, world);
            let found = (0..c.walkers.len()).find_map(|i| {
                let w = &c.walkers[i];
                if !c.is_about(i) || w.speed < 0.8 || w.sits() || c.street.body(i).is_some() {
                    return None;
                }
                let at = w.pos + Vec3::new(w.yaw.sin(), 0.0, w.yaw.cos()) * far;
                let at = at.with_y(world.ground_below(at + Vec3::Y));
                let sees = crate::play::combat::raycast::line_of_sight(world, w.pos + Vec3::Y * 1.6, at + Vec3::Y * 1.6, 0.0);
                (sees && !world.blocked(at, 0.4) && (at.y - w.pos.y).abs() < 0.8).then_some((i, at))
            });
            if let Some(f) = found {
                return f;
            }
        }
        panic!("nobody walks in the town");
    }

    /// The player raises a gun before people who walk by: they see it, each does what they are
    /// like, nobody runs past the gun, and once it is gone the day goes on.
    #[test]
    fn who_sees_the_gun_freezes_or_runs_and_the_rest_walk_on() {
        let world = IslandWorld::new(test_layout());
        let (mut runs, mut stays, mut hurries, mut said, mut turned) = (0, 0, 0, 0, 0);
        for round in 0..8 {
            let mut c = town(&world, 8.0 + round as f32 * 1.3);
            let (i, at) = somebody(&mut c, &world, 7.0);
            c.player = Some(at);
            for _ in 0..30 {
                step(&mut c, &world);
            }
            assert!(c.street.body(i).is_none(), "nobody minds somebody who only stands there");
            let to = c.walkers[i].pos + Vec3::Y * 1.2 - (at + Vec3::Y * 1.6);
            c.street.gun = Some(to.normalize());
            let before = c.walkers[i].pos.distance(at);
            let mut seen = None;
            for s in 0..90 {
                step(&mut c, &world);
                if seen.is_none() && c.street.body(i).is_some() {
                    seen = Some(s as f32 * STEP);
                }
            }
            // Whoever turned a corner in that moment has it behind them, and is right to walk on.
            let w = &c.walkers[i];
            if seen.is_none() && (at - w.pos).dot(Vec3::new(w.yaw.sin(), 0.0, w.yaw.cos())) < 0.0 {
                turned += 1;
                continue;
            }
            let took = seen.expect("sees the gun before them");
            assert!((0.2..1.2).contains(&took), "{took} s");
            let (body, mut nearest) = (c.street.body(i), f32::INFINITY);
            said += usize::from(c.street.said.iter().any(|s| s.who == i && !s.words.is_empty()));
            for _ in 0..(6 * 60) {
                step(&mut c, &world);
                nearest = nearest.min(c.walkers[i].pos.distance(at));
            }
            let far = c.walkers[i].pos.distance(at);
            println!("{round}: after {took:.2} s {body:?}, {before:.1} m, nearest {nearest:.1}, then {far:.1} m, {:?}", c.street.said.last());
            match c.street.body(i).or(body) {
                Some(Body::Runs) => {
                    runs += 1;
                    assert!(nearest > 2.5 && far > before + 6.0 || c.walkers[i].inside.is_some(), "ran {before} to {far}, nearest {nearest}");
                }
                Some(Body::Holds) => {
                    stays += 1;
                    let to = at - c.walkers[i].pos;
                    assert!(wrap_pi(to.x.atan2(to.z) - c.walkers[i].yaw).abs() < 0.2 && c.walkers[i].speed < 0.05, "stands and stares");
                }
                _ => hurries += 1,
            }
            // The gun goes away, and so does the player.
            (c.street.gun, c.player) = (None, None);
            for _ in 0..(40 * 60) {
                step(&mut c, &world);
            }
            assert!(c.street.busy.iter().flatten().all(|b| b.body != Body::Holds), "nobody stands there for ever");
        }
        println!("{runs} ran, {stays} stood still, {hurries} went for the police, {said} said something");
        assert!(runs > 0 && stays > 0 && said > 3 && turned < 3);
    }

    /// A shot is heard round the corner, and nobody has to see it.
    #[test]
    fn a_shot_is_heard_all_over_the_square() {
        let world = IslandWorld::new(test_layout());
        let mut c = town(&world, 11.0);
        let (i, _) = somebody(&mut c, &world, 6.0);
        let w = &c.walkers[i];
        c.player = Some(w.pos - Vec3::new(w.yaw.sin(), 0.0, w.yaw.cos()) * 30.0);
        (c.street.gun, c.street.bang) = (Some(Vec3::Y), true);
        step(&mut c, &world);
        assert!(c.street.senses[i].knows && c.street.body(i).is_some());
        println!("{:?}", c.street.body(i));
    }

    #[test]
    fn a_wall_in_between_or_a_turned_back_hides_the_gun() {
        let world = IslandWorld::new(test_layout());
        let mut c = town(&world, 11.0);
        let (i, _) = somebody(&mut c, &world, 6.0);
        // Always behind them, and not in line with them.
        for _ in 0..90 {
            let w = &c.walkers[i];
            let back = w.pos - Vec3::new(w.yaw.sin(), 0.0, w.yaw.cos()) * 5.0;
            c.player = Some(back.with_y(w.pos.y));
            c.street.gun = Some(Vec3::NEG_Y);
            step(&mut c, &world);
            assert!(!c.street.senses[i].knows);
        }
    }

    /// Hello to everybody who comes by: they answer in words, and stop for it if they care to.
    #[test]
    fn people_answer_the_player_in_words() {
        let world = IslandWorld::new(test_layout());
        let mut c = town(&world, 10.0);
        let (mut said, mut stops) = (Vec::new(), 0);
        for _ in 0..20 {
            if said.len() == 5 {
                break;
            }
            c.player = None;
            let (i, _) = somebody(&mut c, &world, 1.5);
            let at = c.walkers[i].pos + Vec3::new(1.0, 0.0, 0.5);
            c.player = Some(at);
            if c.passer_by(at) != Some(i) {
                continue;
            }
            c.hello(i);
            let l = c.street.said.pop().expect("says something");
            assert!(!l.aloud, "without voices it can only be read");
            assert_eq!(l.who, i);
            println!("{}: {} ({:?})", l.name, l.words, l.does);
            said.push(l.words);
            for _ in 0..60 {
                step(&mut c, &world);
            }
            stops += usize::from(c.street.body(i) == Some(Body::Holds) && c.walkers[i].speed < 0.1);
            for _ in 0..(20 * 60) {
                step(&mut c, &world);
            }
            assert!(c.street.body(i).is_none(), "goes on with the day");
        }
        assert!(said.len() >= 4 && stops >= 1, "{said:?}, {stops} stopped");
    }

    /// With voices recorded, the answer is heard, in the same voice every time.
    #[test]
    fn a_recorded_answer_is_heard() {
        let world = IslandWorld::new(test_layout());
        let mut c = town(&world, 10.0);
        let dir = crate::play::voices::tests::cast_folder("street");
        c.cast = crate::play::voices::VoiceCast::read(&dir);
        let (i, _) = somebody(&mut c, &world, 1.5);
        c.player = Some(c.walkers[i].pos + Vec3::new(1.0, 0.0, 0.5));
        assert!(c.speaks(i, "Good morning.", Does::Greets) && c.voices[i].talks());
        let voice = c.voice_of[i];
        assert!(voice.is_some() && c.speaks(i, "Get out!", Does::Flees) && c.voice_of[i] == voice);
        assert_eq!(c.voice_efforts[i], VoiceEffort::Shouting);
        assert!(!c.speaks(i, "You held up Dot's Diner.", Does::Warns));
        // Another one gets the other voice.
        let j = (i + 1) % c.walkers.len();
        assert!(c.speaks(j, "Get out!", Does::Warns) && c.voice_of[j] != voice);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Close behind one person wherever they go, all their way: in the end they do something about
    /// it. Somebody who walks the other way never minds.
    #[test]
    fn who_is_followed_notices_in_the_end() {
        let world = IslandWorld::new(test_layout());
        let mut minded = Vec::new();
        for round in 0..5 {
            let mut c = town(&world, 8.0 + round as f32 * 2.0);
            let (i, _) = somebody(&mut c, &world, 3.0);
            let mut trail = std::collections::VecDeque::new();
            let mut t = 0.0;
            for _ in 0..(400 * 60) {
                let w = &c.walkers[i];
                if w.speed > 0.5 {
                    t += STEP;
                    trail.push_back(w.pos);
                }
                if trail.len() > 200 {
                    c.player = trail.pop_front();
                }
                step(&mut c, &world);
                if c.street.body(i).is_some() || c.walkers[i].inside.is_some() {
                    break;
                }
            }
            println!("{round}: {:?} after {t:.0} s on foot, {:?}", c.street.body(i), c.street.said.last());
            if c.street.body(i).is_some() {
                assert!(t > 20.0, "nobody minds somebody who happens to go the same way: {t}");
                minded.push(t);
            }
        }
        assert!(minded.len() >= 2, "{minded:?}");
    }

    /// An officer on patrol in the open, with the player in front of them, who is looked for or not.
    fn before_an_officer(world: &IslandWorld, far: f32, wanted: bool) -> (Crowd, usize) {
        let mut c = town(world, 10.0);
        for _ in 0..(1200 * 60) {
            step(&mut c, world);
            let l = c.lives.as_ref().unwrap();
            let on = (0..c.walkers.len()).find(|&i| l.world.on_duty(l.who[i]) && c.is_about(i) && !c.walkers[i].sits());
            let Some(i) = on else { continue };
            let w = &c.walkers[i];
            let at = w.pos + Vec3::new(w.yaw.sin(), 0.0, w.yaw.cos()) * far;
            let at = Vec3::new(at.x, c.nav.stand_height(world, at.xz()), at.z);
            let eyes = Vec3::Y * 1.6;
            if world.blocked(at, 0.4) || (at.y - w.pos.y).abs() > 1.0 || !crate::play::combat::raycast::line_of_sight(world, at + eyes, w.pos + eyes, 0.0) || !l.paths.clear(w.pos.xz(), at.xz()) {
                continue;
            }
            if wanted {
                c.lives.as_mut().unwrap().world.sought_for(1.5);
            }
            c.player = Some(at);
            return (c, i);
        }
        panic!("no officer walks about");
    }

    /// Who is looked for and stands still is taken in, and that was that.
    #[test]
    fn an_officer_takes_in_who_is_looked_for() {
        let world = IslandWorld::new(test_layout());
        let (mut c, i) = before_an_officer(&world, 9.0, false);
        for _ in 0..(6 * 60) {
            step(&mut c, &world);
        }
        assert!(c.street.body(i).is_none() && c.street.taken.is_none(), "nobody is looked for");
        let (mut c, i) = before_an_officer(&world, 9.0, true);
        let (mut said, mut told, mut t) = (None, None, 0.0);
        while c.street.taken.is_none() && t < 20.0 {
            step(&mut c, &world);
            t += STEP;
            said = said.or(c.street.said.pop());
            told = told.or(c.street.news.take());
        }
        println!("{said:?} after {t:.1} s");
        assert_eq!(c.street.taken, Some(i));
        assert!(said.is_some_and(|s| s.does == Does::Stops && !s.words.is_empty()));
        assert_eq!((told, c.street.news), (Some("The police are looking for you."), None));
        assert!(c.lives.as_ref().unwrap().world.sought().is_none());
        c.street.taken = None;
        for _ in 0..(6 * 60) {
            step(&mut c, &world);
        }
        assert!(c.street.taken.is_none() && c.street.body(i).is_none(), "once is enough");
    }

    /// Who runs is run after, but a sprint shakes them off, and they are looked for all the more.
    #[test]
    fn an_officer_runs_after_and_can_be_shaken_off() {
        let world = IslandWorld::new(test_layout());
        let (mut c, i) = before_an_officer(&world, 9.0, true);
        let days = |c: &Crowd| c.lives.as_ref().unwrap().world.sought().map_or(0.0, |s| s.days);
        let was = days(&c);
        for _ in 0..90 {
            step(&mut c, &world);
        }
        assert_eq!(c.street.body(i), Some(Body::Chases));
        // Along the streets, away from them.
        let (from, start) = (c.walkers[i].pos, c.player.unwrap());
        let far = (0..24).map(|k| start.xz() + Vec2::from_angle(k as f32 * 0.262) * 60.0).map(|to| way(c.lives.as_ref(), &c.nav, start.xz(), to)).filter(|r| r.len() > 1).max_by(|a, b| {
            let off = |r: &Vec<Vec2>| r.last().unwrap().distance(from.xz()) - 0.5 * r.windows(2).map(|p| p[0].distance(p[1])).sum::<f32>();
            off(a).total_cmp(&off(b))
        });
        let (far, mut leg, mut fastest, mut t) = (far.unwrap(), 1, 0.0f32, 0.0);
        while c.street.body(i) == Some(Body::Chases) && t < 60.0 {
            let mut p = c.player.unwrap();
            if let Some(&to) = far.get(leg) {
                let d = to - p.xz();
                let on = p.xz() + d.clamp_length_max(6.6 * STEP);
                p = Vec3::new(on.x, c.nav.stand_height(&world, on), on.y);
                leg += usize::from(d.length() < 0.2);
            } else {
                // Round the corner, and gone.
                p = Vec3::new(far[far.len() - 1].x, p.y, far[far.len() - 1].y) + Vec3::Y * -40.0;
            }
            c.player = Some(p);
            step(&mut c, &world);
            fastest = fastest.max(c.walkers[i].speed);
            t += STEP;
        }
        println!("{fastest:.1} m/s, {:.0} m run, gone after {t:.0} s, looked for {was} and then {} days", c.walkers[i].pos.distance(from), days(&c));
        assert!(fastest > 4.0 && c.walkers[i].pos.distance(from) > 10.0 && c.street.taken.is_none());
        assert!(t < 60.0 && days(&c) > was + 1.0);
    }
}
