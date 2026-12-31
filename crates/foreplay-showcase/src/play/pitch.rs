//! Friends who play outdoors: soccer, two ice hockey teams and roller hockey on the meadow
//! ([`crate::grounds`]) and hacky sack on the harbour. They play by themselves for as long as somebody
//! is near enough to see it, and the player can join in and leave again.
//!
//! Who has the ball, where feet go and what the ball does is all
//! [`foreplay_motion`]'s ([`Kickabout`], [`Circle`], [`Match`], [`Shinny`]); here are the people, the
//! places and the keys.

use super::people::{Clothed, Fitting, GamePerson, Laid, FAR_HAIR};
use super::rpg::content::Place;
use super::rpg::npc::Places;
use super::stands::Stands;
use super::hockey_kit::{LINES, OUT, Worn, FOXES};
use super::{sports, wardrobe, DynDraw};
use crate::grounds::{Field, Floor};
use crate::layout::Layout;
use crate::mesh::Mesh;
use crate::workers::Away;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_gameplay::WorldQuery;
use foreplay_motion::ball::{Ball, Goal, Make};
use foreplay_motion::footbag::{self, Circle, Hacker};
use foreplay_motion::goalie::{self, Goalie};
use foreplay_motion::hockey::{self, Icing, Match, Rink, Shinny, Skater};
use foreplay_motion::ice::Runners;
use foreplay_motion::soccer::{self, Footballer, Kickabout, Playing};
use foreplay_people::playing::Athlete;
use foreplay_people::FaceMuscles;
use std::sync::{mpsc, Arc};

/// One step of play.
const DT: f32 = 1.0 / 60.0;
/// Seconds between the walk and the game, softly.
const BLEND: f32 = 0.45;
/// Friends are made when somebody comes this near, play for whoever is within
/// `PLAYS` and are seen from `SEEN` (m).
const COMES: f32 = 150.0;
const PLAYS: f32 = 130.0;
const SEEN: f32 = 110.0;
/// Seconds that a wish to kick lasts.
const MEANT: f32 = 1.2;

/// Skates are laced for the player when they come this near to the ice (m).
const LACES: f32 = 45.0;

/// Who plays soccer, who hacky sack, who is in the hockey teams ([`LINES`]) and who plays
/// hockey on wheels.
pub const FOOTBALLERS: [&str; 3] = ["Arjun", "Zuri", "Lachlan"];
pub const HACKERS: [&str; 3] = ["Noelani", "Casper", "Haru"];
pub const SKATERS: [&str; LINES.len()] = {
    let mut all = [""; LINES.len()];
    let mut i = 0;
    while i < all.len() {
        all[i] = LINES[i].0;
        i += 1;
    }
    all
};
pub const ROLLERS: [&str; 3] = ["Keola", "Nia", "Jabari"];

enum Play {
    Soccer(Kickabout),
    Hacky(Circle),
    Hockey(Shinny),
    /// The friends are numbered as in [`LINES`], and then comes the player.
    Match(Box<Match>),
}

/// What a body does at play.
#[derive(Clone, Copy)]
enum Now<'a> {
    Ground(&'a Playing),
    Ice(&'a Icing),
}

impl Play {
    fn step(&mut self) {
        match self {
            Self::Soccer(g) => {
                g.step(DT);
            }
            Self::Hacky(g) => {
                g.step(DT);
            }
            Self::Hockey(g) => {
                g.step(DT);
            }
            Self::Match(g) => {
                g.step(DT);
            }
        }
    }

    fn ball(&self) -> &Ball {
        match self {
            Self::Soccer(g) => &g.ball,
            Self::Hacky(g) => &g.bag,
            Self::Hockey(g) => &g.puck,
            Self::Match(g) => &g.puck,
        }
    }

    fn now(&self, i: usize) -> Now<'_> {
        match self {
            Self::Soccer(g) => Now::Ground(&g.now[i]),
            Self::Hacky(g) => Now::Ground(&g.now[i]),
            Self::Hockey(g) => Now::Ice(&g.now[i]),
            Self::Match(g) => Now::Ice(match Self::spot(i) {
                Spot::Out(k) => &g.now[k],
                Spot::Net(k) => &g.keeps[k],
            }),
        }
    }

    /// Whether `i` just sent the ball or the puck on.
    fn kicked(&self, i: usize) -> bool {
        match self.now(i) {
            Now::Ground(n) => n.kicked,
            Now::Ice(n) => n.sent,
        }
    }

    /// Whether `i` skates after a puck still: who means to shoot then means it for longer.
    fn waits(&self, i: usize) -> bool {
        self.skater(i).is_some_and(|s| !s.has())
    }

    /// Where a match keeps number `i`.
    fn spot(i: usize) -> Spot {
        match i {
            i if i < OUT => Spot::Out(i),
            i if i < LINES.len() => Spot::Net(i - OUT),
            i => Spot::Out(i - LINES.len() + OUT),
        }
    }

    fn skater(&self, i: usize) -> Option<&Skater> {
        match (self, Self::spot(i)) {
            (Self::Hockey(g), _) => Some(&g.players[i]),
            (Self::Match(g), Spot::Out(k)) => Some(&g.players[k]),
            _ => None,
        }
    }

    /// The goalie that `i` is.
    fn keeper(&self, i: usize) -> Option<&Goalie> {
        match (self, Self::spot(i)) {
            (Self::Match(g), Spot::Net(k)) => Some(&g.goalies[k]),
            _ => None,
        }
    }

    /// Whether `a` passes to `b`.
    fn together(&self, a: usize, b: usize) -> bool {
        match (self, Self::spot(a), Self::spot(b)) {
            (Self::Match(g), Spot::Out(a), Spot::Out(b)) => g.team[a] == g.team[b],
            (Self::Match(_), ..) => false,
            _ => true,
        }
    }

    /// `i` goes home.
    fn leave(&mut self, i: usize) {
        match self {
            Self::Soccer(g) => {
                g.leave(i);
            }
            Self::Hacky(g) => {
                g.leave(i);
            }
            Self::Hockey(g) => {
                g.leave(i);
            }
            Self::Match(g) => {
                if let Spot::Out(k) = Self::spot(i) {
                    g.leave(k);
                }
            }
        }
    }

    /// Where they are, their heading and their velocity, on the field.
    fn place(&self, i: usize) -> (Vec3, f32, Vec3) {
        match self {
            Self::Soccer(g) => g.players[i].place(),
            Self::Hacky(g) => g.players[i].place(),
            Self::Hockey(g) => g.players[i].place(),
            Self::Match(g) => match Self::spot(i) {
                Spot::Out(k) => g.players[k].place(),
                Spot::Net(k) => g.goalies[k].place(),
            },
        }
    }

    fn busy(&self, i: usize) -> bool {
        match self {
            Self::Soccer(g) => g.players[i].busy(),
            Self::Hacky(g) => g.players[i].busy(),
            // Nobody steps off at full speed.
            Self::Hockey(_) | Self::Match(_) => self.skater(i).is_some_and(|s| s.busy() || s.place().2.length() > 0.7),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Soccer(g) => g.players.len(),
            Self::Hacky(g) => g.players.len(),
            Self::Hockey(g) => g.players.len(),
            Self::Match(g) => g.players.len() + g.goalies.len(),
        }
    }
}

/// Somebody in a match: on the ice, or in the net of a team.
enum Spot {
    Out(usize),
    Net(usize),
}

/// The stick and the runners under the skates of somebody, and what they have on in a team.
struct Gear {
    kit: Option<Worn>,
    size: f32,
    stick: Arc<Mesh>,
    runner: Arc<Mesh>,
}

impl Gear {
    fn new(size: f32, on: Runners, i: usize, kit: Option<Worn>) -> Self {
        let (mut stick, mut runner) = (Mesh::default(), Mesh::default());
        match &kit {
            Some(kit) => kit.stick(&mut stick, size),
            None => sports::stick(&mut stick, size, 1),
        }
        // Everybody has wheels of their own colour.
        let wheels = [Vec3::new(0.013, 0.53, 0.58), Vec3::new(0.86, 0.006, 0.25), Vec3::new(0.90, 0.70, 0.015), Vec3::new(0.29, 0.76, 0.01)];
        sports::under(&mut runner, size, on, wheels[i % wheels.len()]);
        Self { kit, size, stick: Arc::new(stick), runner: Arc::new(runner) }
    }

    fn draws<'a>(&'a self, now: &'a Icing, shields: &'a [goalie::Gear], world: Mat4) -> impl Iterator<Item = DynDraw> + 'a {
        let put = move |mesh: &Arc<Mesh>, (at, turn): (Vec3, Quat)| DynDraw { skin: None, mesh: mesh.clone(), model: world * Mat4::from_rotation_translation(turn, at) };
        let runners = now.edges.iter().flatten().map(move |e| put(&self.runner, e.frame(self.size)));
        let shields = self.kit.iter().flat_map(move |k| k.shields(shields, world));
        runners.chain([put(&self.stick, now.stick.frame())]).chain(shields)
    }
}

/// Somebody with a body who follows the game.
struct Friend {
    who: Away<Box<Posed>>,
    /// As last drawn, and where they were then.
    seen: Option<(Vec<DynDraw>, Vec3)>,
}

/// What it takes to pose somebody.
struct Posed {
    body: GamePerson,
    me: Athlete,
    gear: Option<Gear>,
    /// Since somebody last looked.
    seen: Option<(Vec<DynDraw>, Vec3)>,
}

impl Friend {
    fn new(body: GamePerson, me: Athlete, gear: Option<Gear>) -> Self {
        Self { who: Away::new(Box::new(Posed { body, me, gear, seen: None })), seen: None }
    }
}

impl Posed {
    /// Takes the pose of `now` on a field placed by `world`, in the world `at`; `shields` are the things of a goalkeeper.
    fn pose(&mut self, now: Now<'_>, shields: &[goalie::Gear], world: Mat4, at: Vec3, t: f32, near: bool) {
        let kit = self.gear.as_mut().and_then(|g| g.kit.as_mut());
        let (mut draws, _) = show(&mut self.body, &mut self.me, kit, now, world, t, None, near);
        if let (Some(gear), Now::Ice(now)) = (&self.gear, now) {
            draws.extend(gear.draws(now, shields, world));
        }
        self.seen = Some((draws, at));
    }
}

enum Comes {
    Body(Box<GamePerson>, Box<Athlete>),
    Clothes(Box<Clothed>),
}

/// What the player means to do now.
#[derive(Clone, Copy, Debug, Default)]
pub struct Keys {
    /// Where to, 0 to 1 long, on the ground.
    pub wish: Vec3,
    /// The way the camera looks.
    pub look: Vec3,
    /// Shoots or passes; kicks the bag on.
    pub kick: bool,
    /// Runs; catches the bag on the foot.
    pub hard: bool,
}

/// The player in a game: always the last of them.
struct Guest {
    me: Athlete,
    gear: Option<Gear>,
    since: f32,
    leaving: Option<f32>,
    /// For so much longer they mean to kick.
    kick: f32,
    /// Since they last did, counted down.
    kicked: f32,
    /// Walking off for so long.
    off: f32,
    eyes: Option<Vec3>,
}

/// One game at its place.
pub struct Game {
    pub name: &'static str,
    pub field: Field,
    names: &'static [&'static str],
    friends: Vec<Option<Friend>>,
    rx: Option<mpsc::Receiver<(usize, Comes)>>,
    /// As long as this is here, somebody waits for clothes.
    waits: Arc<()>,
    play: Option<Play>,
    guest: Option<Guest>,
    clock: f32,
    /// How far the ground is over the field where everybody is, and last
    /// where the ball is.
    lifts: Vec<f32>,
    ball: Arc<Mesh>,
    goals: Vec<(Arc<Mesh>, Mat4)>,
    /// The player's skates, while they are laced and once they are.
    skates: Option<mpsc::Receiver<Clothed>>,
    laced: Option<Clothed>,
    /// They have them on, and `laced` is their own shoes.
    changed: bool,
}

fn flat(p: Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

impl Game {
    fn new(name: &'static str, names: &'static [&'static str], field: Field) -> Self {
        let mut ball = Mesh::default();
        let mut goals = vec![];
        let hockey = field.floor != Floor::Grass;
        if name == "soccer" {
            sports::soccer_ball(&mut ball, 96);
            goals.extend(field.goals());
        } else if hockey {
            sports::puck(&mut ball);
            goals.extend(field.hockey_goals());
        } else {
            sports::footbag(&mut ball, 48);
        }
        let goals = goals
            .iter()
            .map(|g| {
                let mut m = Mesh::default();
                sports::goal(&mut m, g, hockey);
                let (at, turn) = sports::stands(g);
                (Arc::new(m), field.frame() * Mat4::from_rotation_translation(turn, at))
            })
            .collect();
        Self { name, field, names, friends: names.iter().map(|_| None).collect(), rx: None, waits: Arc::new(()), play: None, guest: None, clock: 0.0, lifts: vec![], ball: Arc::new(ball), goals, skates: None, laced: None, changed: false }
    }

    fn soccer(field: Field) -> Self {
        Self::new("soccer", &FOOTBALLERS, field)
    }

    /// On the cobbles of the harbour, away from what is at `keep` (place and
    /// radius).
    fn hacky(places: &Places, world: &dyn WorldQuery, keep: &[(Vec3, f32)]) -> Option<Self> {
        let (middle, _) = places.resolve(Place::HarbourPlaza);
        let fits = |p: Vec2, wide: f32| {
            let y = world.height(p.x, p.y);
            let free = keep.iter().all(|(k, r)| flat(*k).distance(p) > r + 2.2);
            free && (0..60).all(|i| {
                let far = (i / 12 + 1) as f32 * 0.2 * wide;
                let q = p + Vec2::from_angle((i % 12) as f32 * 0.5236 + far) * far;
                let h = world.height(q.x, q.y);
                // They stand within two metres and a half; past that it only has to be free.
                let even = (h - y).abs() < if far < 2.5 { 0.04 } else { 0.3 };
                even && !world.blocked(Vec3::new(q.x, h, q.y), 0.45) && world.water_at(Vec3::new(q.x, h, q.y), 0.0).is_none_or(|w| w.height < h - 0.5)
            })
        };
        // As much room as there is, for the ones who watch too.
        let spots = || (0..30).flat_map(|r| (0..40).map(move |a| (r, a))).map(|(r, a)| middle + Vec2::from_angle(a as f32 * 0.157) * (12.4 + 0.8 * r as f32));
        let at = [5.0, 4.2, 3.4, 2.7].into_iter().find_map(|wide| spots().find(|p| fits(*p, wide)))?;
        let field = Field { at: Vec3::new(at.x, world.height(at.x, at.y), at.y), turn: Quat::IDENTITY, half: Vec2::splat(1.4), corner: 0.0, floor: Floor::Grass };
        Some(Self::new("hacky sack", &HACKERS, field))
    }

    fn hockey(field: Field) -> Self {
        Self::new("hockey", &SKATERS, field)
    }

    fn roller(field: Field) -> Self {
        Self::new("roller hockey", &ROLLERS, field)
    }

    /// What is under their boots here, if they skate.
    fn runners(&self) -> Option<Runners> {
        match self.field.floor {
            Floor::Grass => None,
            Floor::Ice => Some(Runners::Blades),
            Floor::Asphalt => Some(Runners::Inline),
        }
    }

    /// Bodies for the friends on a worker thread, and then their clothes.
    fn call(&mut self) {
        let (tx, rx) = mpsc::channel();
        let (names, waits) = (self.names, Arc::downgrade(&self.waits));
        let work = move || {
            let mut undressed = Vec::new();
            for (i, name) in names.iter().enumerate() {
                let Some(body) = GamePerson::named_in(name, FAR_HAIR, |o| wardrobe::painted(name, o)) else { continue };
                let Some(me) = Athlete::new(&body.person) else { continue };
                undressed.push((i, *name, name.to_string(), body.fitting()));
                if tx.send((i, Comes::Body(Box::new(body), Box::new(me)))).is_err() {
                    return;
                }
            }
            // Tests have better things to do.
            if cfg!(test) {
                return;
            }
            wardrobe::keep_dressed(&undressed, &|| waits.strong_count() > 0, |i, c| tx.send((i, Comes::Clothes(Box::new(c)))).is_ok());
        };
        std::thread::Builder::new().name("friends".into()).spawn(work).ok();
        self.rx = Some(rx);
    }

    fn apply(&mut self, i: usize, c: Comes) {
        match c {
            Comes::Body(body, me) => {
                let gear = self.gear(&body, &me, i);
                self.friends[i] = Some(Friend::new(*body, *me, gear));
            }
            Comes::Clothes(c) => {
                if let Some(f) = &mut self.friends[i] {
                    f.who.body.change_into(*c);
                }
            }
        }
    }

    fn poll(&mut self) {
        let Some(rx) = self.rx.take() else { return };
        let wait = std::env::var_os("FP_WAIT_MODELS").is_some();
        while let Some((i, c)) = if wait { rx.recv().ok() } else { rx.try_recv().ok() } {
            self.apply(i, c);
        }
        self.rx = Some(rx);
        if self.play.is_none() && self.friends.iter().all(Option::is_some) {
            self.begin();
        }
    }

    /// Block until nearby friend bodies arrive so tests start play on a deterministic tick.
    #[cfg(test)]
    pub(crate) fn wait_ready(&mut self, eye: Vec3) {
        if self.play.is_some() {
            return;
        }
        if self.rx.is_none() && self.field.at.distance(eye) < COMES {
            self.call();
        }
        if let Some(rx) = self.rx.take() {
            while let Ok((i, c)) = rx.recv() {
                self.apply(i, c);
            }
            // Keep the drained channel so `step()` does not spawn a second thread.
            self.rx = Some(rx);
        }
        if self.play.is_none() && self.friends.iter().all(Option::is_some) {
            self.begin();
        }
    }

    /// Number `i` of the friends is `body`, and the player comes after them.
    fn gear(&self, body: &GamePerson, me: &Athlete, i: usize) -> Option<Gear> {
        let (on, size) = (self.runners()?, me.build().size);
        let kit = self.is_match().then(|| Worn::new(body, size, LINES.get(i).map_or(FOXES, |l| l.1), (OUT..LINES.len()).contains(&i)));
        Some(Gear::new(size, on, i, kit))
    }

    /// Two teams on the ice, and not friends with one puck.
    fn is_match(&self) -> bool {
        self.field.floor == Floor::Ice
    }

    fn begin(&mut self) {
        let builds: Vec<_> = self.friends.iter_mut().flatten().map(|f| f.who.me.build().clone()).collect();
        let builds = builds.into_iter();
        self.play = Some(if self.name == "soccer" {
            let homes = [Vec3::new(-2.6, 0.0, 3.0), Vec3::new(2.8, 0.0, 0.5), Vec3::new(-0.8, 0.0, -3.6)];
            let players = builds.zip(homes).enumerate().map(|(i, (b, at))| Footballer::new(b, at, 1.0 + 2.0 * i as f32, 0.72 + 0.08 * i as f32, i as u32 + 3)).collect();
            let mut g = Kickabout::new(players, Ball::of(Make::SOCCER, Vec3::new(-1.6, Make::SOCCER.radius, 2.2)), self.field.goals().to_vec(), 11);
            g.mown = Some(self.field.half + 1.5);
            g.fence = Some((Vec3::ZERO, self.field.half.y + 3.5));
            Play::Soccer(g)
        } else if self.is_match() {
            let rink = Rink { middle: Vec3::ZERO, half: self.field.half, corner: self.field.corner };
            let goals = self.field.hockey_goals();
            let mut out: Vec<Skater> = vec![];
            let mut net: Vec<Goalie> = vec![];
            for (i, b) in builds.enumerate() {
                if i < OUT {
                    out.push(Skater::new(b, Vec3::X * (2.0 * i as f32 - 5.0), 0.0, 0.78 + 0.03 * (i % 3) as f32, i as u32 + 3));
                } else {
                    net.push(Goalie::new(b, goals[i - OUT], 0.85, i as u32 + 3));
                }
            }
            let (Ok(goalies), herons) = (<[Goalie; 2]>::try_from(net), out.split_off(OUT / 2)) else { return };
            Play::Match(Box::new(Match::new([out, herons], goalies, Ball::of(Make::PUCK, Vec3::Y * Make::PUCK_HIGH), goals, rink, 5)))
        } else if let Some(on) = self.runners() {
            let homes = [Vec3::new(-2.0, 0.0, 4.0), Vec3::new(2.5, 0.0, 0.5), Vec3::new(-1.0, 0.0, -4.0)];
            let players = builds.zip(homes).enumerate().map(|(i, (b, at))| Skater::new(b, at, 1.0 + 2.0 * i as f32, 0.76 + 0.07 * i as f32, i as u32 + 3).on(on)).collect();
            let rink = Rink { middle: Vec3::ZERO, half: self.field.half, corner: self.field.corner };
            Play::Hockey(Shinny::new(players, Ball::of(Make::PUCK, Vec3::new(-1.0, Make::PUCK_HIGH, 2.5)), self.field.hockey_goals().to_vec(), rink, 5))
        } else {
            Play::Hacky(Circle::new(builds.map(|b| (b, 0.93)).collect(), Vec3::ZERO, 6))
        });
        // Nobody is seen before they stand.
        self.play.iter_mut().for_each(Play::step);
    }

    /// Where everybody is, for others to go round them.
    fn positions(&self) -> impl Iterator<Item = Vec3> + '_ {
        let friends = if self.play.is_some() { self.names.len() } else { 0 };
        (0..friends).filter_map(|i| Some(self.frame(i).transform_point3(self.play.as_ref()?.place(i).0)))
    }

    /// From the field to the world, for number `i`; past the last of them for
    /// the ball.
    fn frame(&self, i: usize) -> Mat4 {
        Mat4::from_translation(Vec3::Y * self.lifts.get(i).copied().unwrap_or(0.0)) * self.field.frame()
    }

    /// Past the lines the land goes its own way.
    fn feel(&mut self, world: &dyn WorldQuery) {
        let Some(play) = &self.play else { return };
        let all = (0..play.len()).map(|i| play.place(i).0).chain([play.ball().at.with_y(0.0)]);
        self.lifts = all
            .map(|p| {
                let w = self.field.frame().transform_point3(p);
                (world.ground_below(w + Vec3::Y * 0.5) - w.y).clamp(-1.5, 1.5)
            })
            .collect();
    }

    /// Whether `p` is where one joins them.
    fn among(&self, p: Vec3) -> bool {
        let d = self.field.local(p);
        let near = match self.name {
            "soccer" => self.field.past(flat(p)) < 1.8,
            // Through the gate and on the ice.
            _ if self.runners().is_some() => self.field.past(flat(p)) < -0.35,
            _ => d.with_y(0.0).length() < 3.2,
        };
        near && d.y.abs() < 1.0
    }

    /// Whether somebody at `p` could join.
    fn beside(&self, p: Vec3) -> bool {
        self.play.is_some() && self.among(p)
    }

    /// `body` joins; not before their skates are laced, on a rink.
    fn enter(&mut self, body: &mut GamePerson, at: Vec3, yaw: f32) -> bool {
        let on = self.runners();
        if on.is_some() && self.laced.is_none() && !cfg!(test) {
            return false;
        }
        let Some(me) = Athlete::new(&body.person) else { return false };
        let (at, yaw) = (self.field.local(at).with_y(0.0), yaw - self.field.heading());
        let b = me.build().clone();
        match &mut self.play {
            Some(Play::Soccer(g)) => {
                g.join(Footballer::new(b, at, yaw, 0.9, 7), at);
            }
            Some(Play::Hacky(g)) => {
                g.join(Hacker::new(b, at, yaw, 0.93, 7));
            }
            Some(Play::Hockey(g)) => {
                g.join(Skater::new(b, at, yaw, 0.9, 7).on(on.unwrap_or_default()));
            }
            Some(Play::Match(g)) => {
                g.join(Skater::new(b, at, yaw, 0.9, 7));
            }
            None => return false,
        }
        if let Some(c) = self.laced.take() {
            self.laced = body.change_into(c);
            (self.changed, body.keeps_on) = (true, true);
        }
        let gear = self.gear(body, &me, self.names.len());
        self.play.iter_mut().for_each(Play::step);
        self.guest = Some(Guest { me, gear, since: 0.0, leaving: None, kick: 0.0, kicked: 0.0, off: 0.0, eyes: None });
        true
    }

    /// Laces skates for the player, who is made like `of`.
    fn lace(&mut self, of: impl FnOnce() -> Fitting) {
        if self.runners().is_none() || self.skates.is_some() || cfg!(test) {
            return;
        }
        let (tx, rx) = mpsc::channel();
        let (of, waits, team) = (of(), Arc::downgrade(&self.waits), self.is_match());
        let work = move || {
            let who = if team { wardrobe::IN_KIT } else { wardrobe::ON_SKATES };
            wardrobe::keep_dressed(&[((), who, who.to_string(), of)], &|| waits.strong_count() > 0, |(), c| tx.send(c).is_ok());
        };
        std::thread::Builder::new().name("skates".into()).spawn(work).ok();
        self.skates = Some(rx);
    }

    fn leave(&mut self) {
        if let Some(g) = &mut self.guest {
            g.leaving.get_or_insert(-1.0);
        }
    }

    /// What the keys mean on the field.
    fn led(&mut self, keys: Keys) {
        let (Some(play), Some(guest)) = (&mut self.play, &mut self.guest) else { return };
        let me = play.len() - 1;
        let back = self.field.turn.inverse();
        let on = |v: Vec3| (back * v).with_y(0.0);
        let (wish, look) = (on(keys.wish), on(keys.look).normalize_or(Vec3::Z));
        let gone = guest.leaving.is_some();
        guest.kick = if keys.kick && !gone { MEANT } else if play.kicked(me) { 0.0 } else { guest.kick - if play.waits(me) { 0.4 * DT } else { DT } };
        let (at, ..) = play.place(me);
        // To whom one looks.
        let friend = (0..me).filter(|i| play.together(me, *i)).map(|i| play.place(i).0).max_by(|a, b| {
            let like = |p: Vec3| (p - at).with_y(0.0).normalize_or_zero().dot(look);
            like(*a).total_cmp(&like(*b))
        });
        match play {
            Play::Soccer(g) => {
                let mut want = if wish.length() > 0.2 && !gone { soccer::Want::Run(wish * if keys.hard { 5.2 } else { 3.2 }) } else { soccer::Want::Watch };
                // While a friend has the ball the key does not stop one's run after it.
                let on_the_way = want != soccer::Want::Watch && g.turn != me;
                if guest.kick > 0.0 && !on_the_way {
                    let seen = g.goals.iter().find(|n| {
                        let l = n.local(at);
                        l.z > 1.5 && (n.at - at).with_y(0.0).normalize_or_zero().dot(look) > 0.8
                    });
                    want = match (seen, friend) {
                        (Some(n), _) => {
                            // Into the corner that one looks at.
                            let far = n.local(at).z / -look.dot(n.out).min(-0.2);
                            let side = n.local(at + look * far).x / (0.5 * n.wide);
                            soccer::Want::Shoot(n.mouth(side.clamp(-0.75, 0.75), 0.34))
                        }
                        (None, Some(p)) => soccer::Want::Pass(p),
                        _ => want,
                    };
                }
                g.led = Some((me, want));
            }
            Play::Hockey(g) => {
                let want = with_puck(if gone { Vec3::ZERO } else { wish }, keys.hard, guest.kick > 0.0, g.players[me].has(), (at, look), &g.goals, friend);
                g.led = Some((me, want));
            }
            Play::Match(g) => {
                // Nobody shoots at their own net.
                let i = g.players.len() - 1;
                let net = g.goals[1 - g.team[i]];
                let want = with_puck(if gone { Vec3::ZERO } else { wish }, keys.hard, guest.kick > 0.0, g.players[i].has(), (at, look), &[net], friend);
                g.led = Some((i, want));
            }
            Play::Hacky(g) => {
                let want = match friend {
                    Some(p) if guest.kick > 0.0 || gone => footbag::Want::To(p),
                    Some(p) if keys.hard => footbag::Want::Stall(p),
                    _ => footbag::Want::Keep,
                };
                g.led = Some((me, want));
                g.going = gone.then_some(me);
                guest.off = if wish.length() > 0.5 { guest.off + DT } else { 0.0 };
                if guest.off > 0.35 {
                    guest.leaving.get_or_insert(-1.0);
                }
            }
        }
        // Who fetches the ball from outside still plays.
        let fetches = play.ball().at.with_y(0.0).distance(at.with_y(0.0)) < 6.0;
        if self.name == "soccer" && self.field.past(flat(self.field.frame().transform_point3(at))) > if fetches { 5.0 } else { 2.5 } {
            guest.leaving.get_or_insert(-1.0);
        }
    }

    /// `dt` seconds on, seen from `eye`, with the player's keys if they play.
    fn step(&mut self, dt: f32, eye: Vec3, keys: Keys, world: &dyn WorldQuery) {
        let far = self.field.at.distance(eye);
        if self.rx.is_none() && far < COMES {
            self.call();
        }
        if far > PLAYS {
            return;
        }
        self.poll();
        self.clock = (self.clock + dt).min(0.1);
        while self.clock >= DT && self.play.is_some() {
            self.clock -= DT;
            self.led(keys);
            let Some(play) = &mut self.play else { return };
            play.step();
            let Some(guest) = &mut self.guest else { continue };
            guest.since += DT;
            let me = play.len() - 1;
            guest.kicked = if play.kicked(me) { 0.12 } else { guest.kicked - DT };
            if let Some(t) = &mut guest.leaving {
                // First they finish what they are at.
                if *t < 0.0 && !play.busy(me) {
                    *t = 0.0;
                } else if *t >= 0.0 {
                    *t += DT;
                }
                if *t > BLEND + 0.1 {
                    play.leave(me);
                    self.guest = None;
                }
            }
        }
        self.feel(world);
    }

    /// The player's place in the world, heading and velocity.
    fn guest_place(&self) -> Option<(Vec3, f32, Vec3)> {
        self.guest.as_ref()?;
        let play = self.play.as_ref()?;
        let (at, yaw, v) = play.place(play.len() - 1);
        Some((self.frame(play.len() - 1).transform_point3(at), yaw + self.field.heading(), self.field.turn * v))
    }

    /// With `aside` they take their poses on threads of their own, and until one is ready the last one goes along with them.
    fn draws(&mut self, eye: Vec3, t: f32, frame: u64, aside: bool) -> Vec<DynDraw> {
        let mut out = Vec::new();
        let far = self.field.at.distance(eye);
        if far > 160.0 {
            return out;
        }
        out.extend(self.goals.iter().map(|(m, at)| DynDraw { skin: None, mesh: m.clone(), model: *at }));
        let Some(play) = &self.play else { return out };
        let frames: Vec<Mat4> = (0..=play.len()).map(|i| self.frame(i)).collect();
        let ball = play.ball();
        out.push(DynDraw { skin: None, mesh: self.ball.clone(), model: frames[play.len()] * Mat4::from_rotation_translation(ball.turn, ball.at) });
        let many = self.friends.len() > 4;
        // everybody has a body of their own, so they can take their poses side by side
        let all = crate::workers::each_mut(&mut self.friends, |i, f| -> Vec<DynDraw> {
            let Some(f) = f else { return Vec::new() };
            let (at, world) = (play.place(i).0, frames[i]);
            let at = world.transform_point3(at);
            let d = at.distance(eye);
            if d > SEEN {
                return Vec::new();
            }
            // Far ones are posed now and then, and go along in between.
            let every = match d {
                // Two whole teams at once are a lot of people.
                d if many && d > 7.0 => if d < 16.0 { 2 } else { 3 },
                d if d < 30.0 => 1,
                _ => 3,
            };
            let near = d < if many { 7.0 } else { 15.0 };
            let shields = play.keeper(i).map_or(&[][..], Goalie::gear);
            let due = f.seen.is_none() || (frame + i as u64).is_multiple_of(every);
            if aside && f.seen.is_some() {
                if let Some(who) = f.who.here() {
                    f.seen = who.seen.take().or(f.seen.take());
                    if due {
                        who.body.from = d;
                        let shields = shields.to_vec();
                        match play.now(i) {
                            Now::Ground(now) => {
                                let now = now.clone();
                                f.who.send(move |w| w.pose(Now::Ground(&now), &shields, world, at, t, near));
                            }
                            Now::Ice(now) => {
                                let now = now.clone();
                                f.who.send(move |w| w.pose(Now::Ice(&now), &shields, world, at, t, near));
                            }
                        }
                    }
                }
            } else if due {
                let who = &mut f.who;
                who.body.from = d;
                who.pose(play.now(i), shields, world, at, t, near);
                f.seen = who.seen.take();
            }
            let Some((seen, was)) = &f.seen else { return Vec::new() };
            let by = Mat4::from_translation(at - *was);
            seen.iter().map(|d| DynDraw { model: by * d.model, ..d.clone() }).collect()
        });
        out.extend(all.into_iter().flatten());
        out
    }
}

/// What a player means who looks along `look` from `at`: skate on, pass to the `friend` they
/// look at, or shoot at one of `goals`.
fn with_puck(wish: Vec3, hard: bool, kick: bool, has: bool, (at, look): (Vec3, Vec3), goals: &[Goal], friend: Option<Vec3>) -> hockey::Want {
    let want = if wish.length() > 0.2 { hockey::Want::Carry(wish * if hard { 5.4 } else { 3.6 }) } else { hockey::Want::Watch };
    // Who has not got it yet skates on, and shoots once it is there.
    if !kick || (want != hockey::Want::Watch && !has) {
        return want;
    }
    // From behind the line or beside it nobody can.
    let seen = goals.iter().find(|n| n.local(at).z > 3.0 && (n.at - at).with_y(0.0).normalize_or_zero().dot(look) > 0.8);
    match (seen, friend) {
        (Some(n), _) => {
            let far = n.local(at).z / -look.dot(n.out).min(-0.2);
            let side = n.local(at + look * far).x / (0.5 * n.wide);
            let to = n.mouth(side.clamp(-0.7, 0.7), 0.4);
            if hard { hockey::Want::Slap(to) } else { hockey::Want::Shoot(to) }
        }
        (None, Some(p)) => hockey::Want::Pass(p),
        _ => want,
    }
}

/// `body` as the game has it, in the `kit` of a team, on a field that is placed by `world`; `walks`
/// is how the walk has them, in the world, and how little of it is left.
#[allow(clippy::too_many_arguments)]
fn show(body: &mut GamePerson, me: &mut Athlete, kit: Option<&mut Worn>, now: Now<'_>, world: Mat4, t: f32, walks: Option<(&Laid, f32)>, near: bool) -> (Vec<DynDraw>, Vec3) {
    let spec = match now {
        Now::Ground(now) => me.pose(&now.body, now.fingers),
        Now::Ice(now) => me.pose_on_ice(now),
    };
    if near {
        body.live(&FaceMuscles::default(), t);
    }
    let (skull, turn) = me.skull();
    let Some(mut laid) = body.lay(&spec, skull, turn) else { return Default::default() };
    if let Some(s) = body.skin.as_mut() {
        s.lay(&mut laid.skin, t);
    }
    if let Some((walks, share)) = walks.filter(|w| w.1 < 1.0) {
        laid.come_from(&walks.moved(world.inverse()), share);
    }
    if near {
        body.let_hair_fall(laid.turn);
    }
    let eyes = world.transform_point3(body.eyes(laid.skull, laid.turn));
    body.flesh_out(&mut laid, world, t);
    let Some(kit) = kit else { return (body.wears(laid, t, world), eyes) };
    let gloves = kit.gloves(body, &mut laid.skin);
    let (at, turn) = (world.transform_point3(laid.skull), world.to_scale_rotation_translation().1 * laid.turn);
    let mut out = body.wears(laid, t, world);
    let head = out.last_mut().map(|hair| kit.on_head(hair, at, turn));
    out.extend(head);
    out.push(DynDraw { skin: None, mesh: Arc::new(gloves), model: world });
    (out, eyes)
}

/// All of them on the island.
#[derive(Default)]
pub struct Games {
    pub all: Vec<Game>,
    /// Friends take their poses beside the game, which never waits for them. How they stand then goes by the time that
    /// takes: not for pictures that must come out the same.
    pub aside: bool,
    frame: u64,
    keys: Keys,
}

impl std::fmt::Debug for Games {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Games").field("all", &self.all.len()).finish()
    }
}

impl Games {
    /// Beside what the `town` has already.
    pub fn new(lay: &Layout, world: &dyn WorldQuery, town: &Stands) -> Self {
        let things = town.stands.iter().map(|s| (s.at, s.wide)).chain(town.court.iter().map(|c| (c.line(), 6.5)));
        let keep: Vec<_> = things.chain(super::crowd::streets(lay)).collect();
        let pitch = lay.pitch.map(Game::soccer);
        let hacky = pitch.is_some().then(|| Game::hacky(&Places::new(lay), world, &keep)).flatten();
        Self { all: pitch.into_iter().chain(hacky).chain(lay.rink.map(Game::hockey)).chain(lay.court.map(Game::roller)).collect(), ..Self::default() }
    }

    /// Wait for nearby friend threads to finish delivering bodies (tests only).
    #[cfg(test)]
    pub(crate) fn wait_ready(&mut self, eye: Vec3) {
        for g in &mut self.all {
            g.wait_ready(eye);
        }
    }

    pub fn step(&mut self, dt: f32, eye: Vec3, world: &dyn WorldQuery) {
        let keys = std::mem::take(&mut self.keys);
        for g in &mut self.all {
            g.step(dt, eye, keys, world);
        }
    }

    /// Where friends are, for others to go round them.
    pub fn positions(&self) -> Vec<Vec3> {
        self.all.iter().flat_map(Game::positions).collect()
    }

    /// The game that somebody at `p` could join.
    pub fn beside(&self, p: Vec3) -> Option<&'static str> {
        self.all.iter().find(|g| g.beside(p)).map(|g| g.name)
    }

    /// Whether `p` is where friends play: nobody fights there.
    pub fn among(&self, p: Vec3) -> bool {
        self.all.iter().any(|g| g.guest.is_some() || g.among(p))
    }

    /// The player joins the one beside them.
    pub fn enter(&mut self, body: &mut GamePerson, at: Vec3, yaw: f32) -> bool {
        self.all.iter_mut().find(|g| g.beside(at)).is_some_and(|g| g.enter(body, at, yaw))
    }

    /// Who the player is, for what they need before they can play.
    pub fn sees(&mut self, body: &mut GamePerson, at: Vec3) {
        for g in &mut self.all {
            // In their own shoes again.
            if g.guest.is_none() && g.changed && let Some(c) = g.laced.take() {
                g.laced = body.change_into(c);
                (g.changed, body.keeps_on) = (false, false);
            }
            if body.is_clothed() && g.field.at.distance(at) < LACES {
                g.lace(|| body.fitting());
            }
            let wait = std::env::var_os("FP_WAIT_MODELS").is_some();
            if let Some(c) = g.skates.as_ref().and_then(|rx| if wait { rx.recv().ok() } else { rx.try_recv().ok() }) {
                // Another set was chosen on the ice: `laced` stays their own shoes.
                if g.changed {
                    body.change_into(c);
                } else {
                    g.laced = Some(c);
                }
            }
        }
    }

    pub fn leave(&mut self) {
        self.all.iter_mut().for_each(Game::leave);
    }

    /// Whether the player is in one of them.
    pub fn playing(&self) -> bool {
        self.all.iter().any(|g| g.guest.is_some())
    }

    /// Whether they have blades or wheels under their feet.
    pub fn skating(&self) -> bool {
        self.all.iter().any(|g| g.runners().is_some() && g.guest.is_some())
    }

    /// What the player wants in the next step.
    pub fn keys(&mut self, keys: Keys) {
        self.keys = keys;
    }

    /// Where the game has the player: place, heading and velocity.
    pub fn guest(&self) -> Option<(Vec3, f32, Vec3)> {
        self.all.iter().find_map(Game::guest_place)
    }

    /// The ball of the game that the player is in, in the world.
    pub fn ball(&self) -> Option<Vec3> {
        let g = self.all.iter().find(|g| g.guest.is_some())?;
        let play = g.play.as_ref()?;
        Some(g.frame(play.len()).transform_point3(play.ball().at))
    }

    /// Whether the player kicked it on, a moment ago.
    pub fn guest_kicked(&self) -> bool {
        self.all.iter().any(|g| g.guest.as_ref().is_some_and(|p| p.kicked > 0.0))
    }

    /// Between the player's eyes, after [`Self::guest_draws`].
    pub fn eyes(&self) -> Option<Vec3> {
        self.all.iter().find_map(|g| g.guest.as_ref()?.eyes)
    }

    pub fn draws(&mut self, eye: Vec3, t: f32) -> Vec<DynDraw> {
        self.frame += 1;
        let (frame, aside) = (self.frame, self.aside);
        crate::workers::each_mut(&mut self.all, |_, g| g.draws(eye, t, frame, aside)).into_iter().flatten().collect()
    }

    /// The player's own body at play; `walks` is how the walk has it, in the
    /// world.
    pub fn guest_draws(&mut self, body: &mut GamePerson, walks: &Laid, t: f32) -> Option<Vec<DynDraw>> {
        let g = self.all.iter_mut().find(|g| g.guest.is_some())?;
        let play = g.play.as_ref()?;
        let me = play.len() - 1;
        let frame = g.frame(me);
        let (guest, play) = (g.guest.as_mut()?, g.play.as_ref()?);
        let back = guest.leaving.map_or(BLEND, |t| BLEND + 0.1 - t.max(0.0));
        let share = (guest.since.min(back) / BLEND).clamp(0.0, 1.0);
        let share = share * share * (3.0 - 2.0 * share);
        let kit = guest.gear.as_mut().and_then(|g| g.kit.as_mut());
        let (mut draws, eyes) = show(body, &mut guest.me, kit, play.now(me), frame, t, Some((walks, share)), true);
        if let (Some(gear), Now::Ice(now)) = (&guest.gear, play.now(me)) {
            draws.extend(gear.draws(now, &[], frame));
        }
        guest.eyes = Some(eyes);
        Some(draws)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::people::PLAYER;
    use crate::play::world::{test_layout, IslandWorld};

    fn games() -> Games {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        Games::new(lay, &world, &crate::play::crowd::Crowd::new(lay, &world, false).stands)
    }

    /// Both games are on the island, and friends play them by themselves on
    /// the ground that is there.
    #[test]
    fn friends_play_on_the_island() {
        let mut all = games();
        let world = IslandWorld::new(test_layout());
        assert_eq!(all.all.iter().map(|g| g.name).collect::<Vec<_>>(), ["soccer", "hacky sack", "hockey", "roller hockey"]);
        for g in &mut all.all {
            g.call();
            for _ in 0..g.names.len() {
                let (i, c) = g.rx.as_ref().unwrap().recv().unwrap();
                let Comes::Body(body, me) = c else { panic!("clothes first") };
                let gear = g.gear(&body, &me, i);
                g.friends[i] = Some(Friend::new(*body, *me, gear));
            }
            g.begin();
            let eye = g.field.at + Vec3::new(3.0, 1.6, 5.0);
            let (mut kicks, mut off) = (0, 0.0f32);
            for i in 0..60 * 60 {
                g.step(DT, eye, Keys::default(), &world);
                let play = g.play.as_ref().unwrap();
                kicks += (0..play.len()).filter(|k| play.kicked(*k)).count();
                if i % 60 == 0 {
                    for p in g.positions() {
                        off = off.max((world.ground_below(p + Vec3::Y * 0.5) - p.y).abs());
                    }
                }
            }
            println!("{} at {}: {kicks} kicks in a minute, feet {off:.3} m off the ground", g.name, g.field.at);
            assert!(kicks > 6 && off < 0.05);
            let draws = g.draws(eye, 60.0, 0, false);
            let began = std::time::Instant::now();
            for i in 1..=10 {
                g.draws(eye, 60.0 + i as f32 * DT, i, false);
            }
            println!("{} points in {} pieces, {:.1} ms to pose them", draws.iter().map(|d| d.mesh.vertices.len()).sum::<usize>(), draws.len(), began.elapsed().as_secs_f32() * 100.0);
            assert!(draws.iter().filter(|d| d.mesh.vertices.len() > 18_000).count() >= g.names.len());
            assert!(draws.iter().all(|d| d.mesh.vertices.iter().all(|v| v.pos.iter().all(|x| x.is_finite()))));
            // Beside the game nobody is missing meanwhile, and they still take new poses.
            let mut looks = std::collections::HashSet::new();
            for i in 12..=30 {
                g.step(DT, eye, Keys::default(), &world);
                let aside = g.draws(eye, 60.0 + i as f32 * DT, i, true);
                assert_eq!(aside.len(), draws.len());
                looks.extend(aside.iter().filter(|d| d.mesh.vertices.len() > 18_000).map(|d| Arc::as_ptr(&d.mesh)));
                g.friends.iter_mut().flatten().for_each(|f| assert!(f.who.me.build().size > 0.0));
            }
            assert!(looks.len() > 2 * g.names.len(), "{} looks", looks.len());
        }
    }

    #[test]
    fn they_are_people_of_their_own() {
        let mut all: Vec<&str> = FOOTBALLERS.iter().chain(&HACKERS).chain(&SKATERS).chain(&ROLLERS).chain(&crate::play::people::TOWN).chain([&PLAYER]).copied().collect();
        let n = all.len();
        all.sort_unstable();
        all.dedup();
        assert_eq!(n, all.len());
    }
}
