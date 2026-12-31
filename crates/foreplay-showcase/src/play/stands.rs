//! Things in town that people use by themselves: a drinking fountain, a bar
//! and an ashtray on the plaza, a basket with a ball ([`Court`]) and a band
//! ([`Band`]).
//!
//! Three systems meet here by nothing but a name. The [`Knack`] says how a
//! thing is used, Eris ([`Cast`]) says who wants to use it now, and
//! [`foreplay_people::User`] does it with that person's own lips and hands.
//! To add a thing: a knack, a model ([`super::things`]) and a line in
//! [`Stands::in_town`].

use super::band::Band;
use super::court::Court;
use super::dancers::Music;
use super::people::{GamePerson, Laid};
use super::rpg::content::Place;
use super::rpg::npc::Places;
use super::things;
use super::DynDraw;
use crate::mesh::Mesh;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_ai::pulls::{NeedAxes, Thing, ThingId};
use foreplay_eris::cast::{Cast, Character, Deed, Life, Open, Role, Who};
use foreplay_eris::inner::Feels;
use foreplay_gameplay::WorldQuery;
use foreplay_motion::feeling::Feels as Affect;
use foreplay_motion::knacks;
use foreplay_motion::using::{Able, Cue, Knack, Lies, Now, Using};
use foreplay_people::{FaceMuscles, PoseSpec, User};
use std::collections::BTreeMap;
use std::sync::Arc;

/// What people need, in the order of [`Life::needs`].
pub const THIRST: u8 = 0;
pub const REST: u8 = 1;
pub const COMPANY: u8 = 2;
pub const PLAY: u8 = 3;
/// Seconds in which each need grows from nothing to all there is.
const GROWS: [f32; 4] = [420.0, 600.0, 700.0, 500.0];

/// Who the player is where spots are kept.
const PLAYER: Who = Who::MAX;

/// Seconds between the walk and the first beat, softly.
const BLEND: f32 = 0.45;

/// One thing at its place.
pub struct Stand {
    pub thing: ThingId,
    pub knack: Knack,
    /// The thing's own middle, on the ground.
    pub at: Vec3,
    pub yaw: f32,
    /// How far its solid parts reach: walkers go round.
    pub wide: f32,
    model: Arc<Mesh>,
}

/// Where somebody is when they use a thing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot {
    /// Which of the things, and which of its spots.
    pub stand: usize,
    pub n: usize,
    /// Their own place: the knack is seen from here, looking along `yaw`.
    pub at: Vec3,
    pub yaw: f32,
    /// Where they come to stand first.
    pub enter: Vec3,
}

impl Spot {
    pub fn frame(&self) -> Mat4 {
        Mat4::from_rotation_translation(Quat::from_rotation_y(self.yaw), self.at)
    }
}

impl Stand {
    pub fn spot(&self, stand: usize, n: usize) -> Spot {
        let p = self.knack.spots[n];
        let at = self.at + Quat::from_rotation_y(self.yaw) * p.at;
        let yaw = self.yaw + p.yaw;
        Spot { stand, n, at, yaw, enter: at + Quat::from_rotation_y(yaw) * self.knack.enter }
    }
}

/// All of them, with who is drawn to what.
pub struct Stands {
    pub stands: Vec<Stand>,
    pub cast: Cast,
    /// Where one plays basketball, if there is room for it.
    pub court: Option<Court>,
    /// Three who play on the plaza, if there is room for them.
    pub band: Option<Band>,
    /// Set while somebody plays: people come and dance ([`super::dancers`]).
    pub music: Option<Music>,
    /// What is played next, while the band is there but rests: people come
    /// for it, and wait on the floor.
    pub soon: Option<Music>,
    /// Game time.
    pub clock: f64,
    /// Glasses that wait on the bar, and cups on the tables.
    waiting: [Arc<Mesh>; 2],
    /// How the day goes for whom, where the living town knows it ([`super::lives`]).
    pub days: BTreeMap<Who, Feels>,
}

impl Stands {
    /// The town's: round the plaza, where there is room.
    /// `streets` are kept clear by whoever plays ball (place and radius); the
    /// band and its dancers stay off the `furniture` too.
    pub fn in_town(places: &Places, world: &dyn WorldQuery, streets: &[(Vec3, f32)], furniture: &[(Vec3, f32)]) -> Self {
        let (plaza, _) = places.resolve(Place::Plaza(0.0, 0.0));
        let mut me = Self { stands: Vec::new(), cast: Cast::new(), court: None, band: None, music: None, soon: None, clock: 0.0, waiting: Default::default(), days: BTreeMap::new() };
        let mut glass = Mesh::default();
        things::glass(&mut glass, Vec3::ZERO, Quat::IDENTITY, 0.100);
        let mut cup = Mesh::default();
        things::cup(&mut cup, Vec3::ZERO, Quat::IDENTITY);
        me.waiting = [glass, cup].map(Arc::new);
        let mut put = |angle: f32, wide: f32, thing: Thing, knack: Knack, build: &dyn Fn(&mut Mesh)| {
            // Off the middle of the plaza, with its back to the edge.
            let free = (0..160).map(|i| {
                let a = angle + (i % 16) as f32 * 0.39;
                Vec2::from_angle(a) * (0.86 - 0.05 * (i / 16) as f32)
            });
            let ok = |p: Vec2| {
                let h = world.height(p.x, p.y);
                (0..12).all(|k| {
                    let q = p + Vec2::from_angle(k as f32 * 0.524) * wide;
                    let y = world.height(q.x, q.y);
                    (y - h).abs() < 0.12 && !world.blocked(Vec3::new(q.x, y, q.y), 0.3)
                }) && !world.blocked(Vec3::new(p.x, h, p.y), 0.5)
                    && me.stands.iter().all(|s| s.at.distance(Vec3::new(p.x, h, p.y)) > s.wide + wide + 1.5)
            };
            let (rim, _) = places.resolve(Place::Plaza(0.0, 1.0));
            let round = rim.distance(plaza);
            let Some(p) = free.map(|d| plaza + d * round).find(|p| ok(*p)) else { return };
            // Its users look out over it, away from the plaza's middle; the
            // thing itself looks at them.
            let to = plaza - p;
            let at = Vec3::new(p.x, world.height(p.x, p.y), p.y);
            let mut s = Stand { thing: ThingId(0), knack, at, yaw: to.x.atan2(to.y), wide, model: Arc::default() };
            let mut thing = thing;
            thing.at = at;
            thing.spots = (0..s.knack.spots.len()).map(|n| s.spot(0, n).enter).collect();
            // They leave when they have had enough, which is told to Eris.
            thing.seconds = f32::INFINITY;
            s.thing = me.cast.things.add(thing);
            let mut model = Mesh::default();
            build(&mut model);
            s.model = Arc::new(model);
            me.stands.push(s);
        };
        put(0.6, 1.9, Thing::new("bar", Vec3::ZERO).gives(COMPANY, 0.9).gives(THIRST, 0.3).from_age(21.0).at_hour(21.0, 6.0).reach(45.0), knacks::bar(1.07, 5), &things::bar);
        put(3.2, 0.7, Thing::new("drinking fountain", Vec3::ZERO).gives(THIRST, 0.9).reach(45.0), knacks::drinking_fountain(0.97), &|m| things::fountain(m, false));
        put(5.1, 0.7, Thing::new("smoke break", Vec3::ZERO).gives(REST, 0.9).from_age(21.0).reach(35.0), knacks::smoke_break(0.75), &things::ash_stand);
        let keep: Vec<_> = me.stands.iter().map(|s| (s.at, s.wide)).chain(streets.iter().copied()).collect();
        me.court = Court::in_town(places, world, &keep).map(|mut c| {
            let mut game = Thing::new("basketball", c.line()).gives(PLAY, 0.9).at_hour(15.0, 8.0).reach(60.0).spots(vec![c.line()]);
            game.seconds = f32::INFINITY;
            c.thing = me.cast.things.add(game);
            c
        });
        let court = me.court.as_ref().map(|c| (c.line(), 7.0));
        let keep: Vec<_> = keep.into_iter().chain(court).chain(furniture.iter().copied()).collect();
        me.band = Band::in_town(places, world, &keep);
        me
    }

    /// Something that stands there already, or is only a place: how it is used, and how far its
    /// solid parts reach. It draws nobody by itself; tells its number.
    pub fn there_is(&mut self, knack: Knack, at: Vec3, yaw: f32, wide: f32) -> usize {
        let mut s = Stand { thing: ThingId(0), knack, at, yaw, wide, model: Arc::default() };
        let n = self.stands.len();
        let mut thing = Thing::new(&s.knack.id, at).spots((0..s.knack.spots.len()).map(|k| s.spot(n, k).enter).collect());
        thing.seconds = f32::INFINITY;
        s.thing = self.cast.things.add(thing);
        self.stands.push(s);
        n
    }

    /// Registers a pre-built [`Knack`] with preset Eris pulls matching `knack.id`, letting `tune`
    /// adjust cluster weighting, cost or reach before inserting into [`Cast::things`].
    pub fn register_knack_with_pulls(
        &mut self,
        knack: Knack,
        at: Vec3,
        yaw: f32,
        wide: f32,
        mesh: Option<Arc<Mesh>>,
        tune: impl FnOnce(&mut Thing),
    ) -> Option<usize> {
        let mut s = Stand { thing: ThingId(0), knack, at, yaw, wide, model: mesh.unwrap_or_default() };
        let n = self.stands.len();
        let spots = (0..s.knack.spots.len()).map(|k| s.spot(n, k).enter).collect();
        let axes = NeedAxes { thirst: THIRST, rest: REST, company: COMPANY, play: PLAY };
        let mut thing = Thing::preset(&s.knack.id, at, spots, axes)?;
        tune(&mut thing);
        thing.from_age = thing.from_age.max(s.knack.min_age);
        thing.seconds = f32::INFINITY;
        s.thing = self.cast.things.add(thing);
        self.stands.push(s);
        Some(n)
    }

    /// Registers a placed object by kind name (`"bench"`, `"chair"`, `"bar"`, `"fountain"`,
    /// `"ashtray"`, `"cafe table"`, `"bed"`, or aliases), deriving its parametric [`Knack`]
    /// and circadian/age-gated Eris [`Thing`] pulls automatically.
    pub fn register_placed(&mut self, kind: &str, at: Vec3, yaw: f32, size: Option<Vec3>, wide: f32, mesh: Option<Arc<Mesh>>) -> Option<usize> {
        let knack = knacks::placed(kind, size)?;
        self.register_knack_with_pulls(knack, at, yaw, wide, mesh, |_| {})
    }

    /// Finds an already-registered stand with `knack.id == id` within `reach` metres of `at`.
    pub fn find_near(&self, id: &str, at: Vec3, reach: f32) -> Option<usize> {
        self.stands
            .iter()
            .enumerate()
            .filter(|(_, s)| s.knack.id == id && s.at.distance(at) < reach)
            .min_by(|(_, a), (_, b)| a.at.distance_squared(at).total_cmp(&b.at.distance_squared(at)))
            .map(|(i, _)| i)
    }

    /// The free spot of `stand` nearest to `from`, kept for `who` until [`Self::free`].
    pub fn keep(&mut self, stand: usize, who: Who, from: Vec3) -> Option<Spot> {
        let (n, _) = self.cast.things.take(self.stands[stand].thing, who, from)?;
        Some(self.stands[stand].spot(stand, n))
    }

    pub fn free(&mut self, spot: &Spot, who: Who) {
        self.cast.things.leave(self.stands[spot.stand].thing, who);
    }

    /// Somebody new, `age` years old.
    pub fn meet(&mut self, at: Vec3, age: f32, seed: u64) -> Who {
        let dice = |k: u64| ((seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k.wrapping_mul(0xD1B5_4A32_D192_ED03)) >> 44) as f32 / (1u32 << 20) as f32;
        let needs = (1..=4).map(|k| dice(k)).collect();
        self.cast.add(Character::new(Role::Bystander, 0, at).living(Life::new(age, needs)))
    }

    /// `dt` seconds of wanting things.
    pub fn step(&mut self, dt: f32, hour: f32) {
        self.cast.hour = hour;
        self.clock += f64::from(dt);
        if let Some(b) = &self.band {
            self.music = b.music(self.clock);
            self.soon = b.next(self.clock);
        }
        for who in 0..self.cast.len() as Who {
            if let Some(l) = self.cast.get_mut(who).life.as_mut() {
                l.needs.iter_mut().zip(GROWS).for_each(|(n, s)| *n = (*n + dt / s).min(1.0));
            }
        }
        self.cast.step(dt, &Open);
    }

    /// What they feel: what Eris says, over a mood from how their day goes.
    /// Whoever got what they needed is in good spirits, whoever goes without
    /// is down. GUESS: how much.
    pub fn mood(&self, who: Who) -> Feels {
        let needs = self.cast.get(who).life.as_ref().map_or(&[][..], |l| &l.needs);
        let lack = if needs.is_empty() { 0.5 } else { needs.iter().sum::<f32>() / needs.len() as f32 };
        if let Some(day) = self.days.get(&who) {
            return day.over(self.cast.feels(who).all());
        }
        let day = Feels { happy: (2.0 * (0.45 - lack)).clamp(0.0, 0.6), sad: (2.0 * (lack - 0.55)).clamp(0.0, 0.6), ..Feels::CALM };
        day.over(self.cast.feels(who).all())
    }

    /// Whether Eris has them play basketball now.
    pub fn plays(&self, who: Who) -> bool {
        self.court.as_ref().is_some_and(|c| self.cast.order(who).deed == Deed::Use(c.thing))
    }

    /// Where Eris sends them now, if to a thing.
    pub fn sent(&self, who: Who) -> Option<Spot> {
        let o = self.cast.order(who);
        let Deed::Use(id) = o.deed else { return None };
        let stand = self.stands.iter().position(|s| s.thing == id)?;
        let to = o.go.unwrap_or(self.cast.get(who).at);
        let spots = (0..self.stands[stand].knack.spots.len()).map(|n| self.stands[stand].spot(stand, n));
        spots.min_by(|a, b| a.enter.distance_squared(to).total_cmp(&b.enter.distance_squared(to)))
    }

    /// The nearest spot within `reach` of `at` that nobody is at.
    pub fn near(&self, at: Vec3, reach: f32, taken: &[Spot]) -> Option<Spot> {
        let all = self.stands.iter().enumerate().flat_map(|(i, s)| (0..s.knack.spots.len()).map(move |n| s.spot(i, n)));
        let off = |s: &Spot| s.enter.distance(at);
        all.filter(|s| off(s) < reach && !taken.contains(s)).min_by(|a, b| off(a).total_cmp(&off(b)))
    }

    /// A spot near `at` for the player, who keeps it until [`Self::left`].
    pub fn taken_by_player(&mut self, at: Vec3, reach: f32) -> Option<Spot> {
        let near = self.near(at, reach, &[])?;
        let thing = self.stands[near.stand].thing;
        let (n, _) = self.cast.things.take(thing, PLAYER, at)?;
        let spot = self.stands[near.stand].spot(near.stand, n);
        if spot.enter.distance(at) > reach {
            self.cast.things.leave(thing, PLAYER);
            return None;
        }
        Some(spot)
    }

    /// The player is done with `spot`.
    pub fn left(&mut self, spot: &Spot) {
        self.cast.things.leave(self.stands[spot.stand].thing, PLAYER);
    }

    /// The things themselves, with a full glass at every free seat.
    pub fn draws(&self, eye: Vec3, taken: &[Spot]) -> Vec<DynDraw> {
        let mut out = self.court.as_ref().map(|c| c.draws(eye)).unwrap_or_default();
        for (i, s) in self.stands.iter().enumerate().filter(|(_, s)| s.at.distance(eye) < 160.0) {
            // Models are seen from a user in the middle of the row.
            if !s.model.indices.is_empty() && !s.knack.spots.is_empty() {
                let n = s.knack.spots.len();
                let mid = s.knack.spots.iter().map(|p| p.at).sum::<Vec3>() / n as f32;
                let yaw = s.yaw + s.knack.spots[n / 2].yaw;
                let at = s.at + Quat::from_rotation_y(s.yaw) * mid;
                let model = Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), at);
                out.push(DynDraw { skin: None, mesh: s.model.clone(), model });
            }
            if s.at.distance(eye) > 40.0 {
                continue;
            }
            for spot in (0..s.knack.spots.len()).map(|n| s.spot(i, n)).filter(|p| !taken.contains(p)) {
                for (item, rest) in s.knack.items.iter().filter_map(|t| Some((t, t.rest?))) {
                    let mesh = self.waiting[usize::from(item.name == "cup")].clone();
                    out.push(DynDraw { skin: None, mesh, model: spot.frame() * Mat4::from_translation(rest) });
                }
            }
        }
        out
    }
}

/// One frame's pose and held items for a person using a [`Stand`], detached from [`Stands`] so
/// laying skin, hair, flesh and clothes can run on a worker thread.
#[derive(Debug)]
pub struct HandPose {
    spec: PoseSpec,
    face: Option<FaceMuscles>,
    affect: Affect,
    skull: Vec3,
    turn: Quat,
    /// Blend weight from the walking pose into the stand pose (`>= 1.0` means steady at the spot).
    pub share: f32,
    frame: Mat4,
    items: Vec<(String, Lies)>,
    fountain: bool,
    near: bool,
}

impl HandPose {
    /// Finishes the pose on `body`, returning `(draws, eye_world_pos)`.
    /// `walks` is only needed while `share < 1.0`.
    pub fn finish(self, body: &mut GamePerson, clock: f32, walks: Option<&Laid>) -> Option<(Vec<DynDraw>, Vec3)> {
        if let Some(face) = &self.face {
            body.feels = body.feels.over(self.affect);
            body.live(face, clock);
        }
        let mut laid = body.lay(&self.spec, self.skull, self.turn)?;
        if let Some(s) = body.skin.as_mut() {
            s.lay(&mut laid.skin, clock);
        }
        // Out of the walk and back into it.
        if self.share < 1.0 {
            if let Some(walks) = walks {
                laid.come_from(&walks.moved(self.frame.inverse()), self.share);
            }
        }
        if self.near {
            body.let_hair_fall(laid.turn);
        }
        let eyes = self.frame.transform_point3(body.eyes(laid.skull, laid.turn));
        body.flesh_out(&mut laid, self.frame, clock);
        let mut out = body.wears(laid, clock, self.frame);
        if !self.near {
            return Some((out, eyes));
        }
        let mut held = Mesh::default();
        for (name, l) in &self.items {
            things::item(&mut held, name, l);
        }
        if self.fountain {
            things::water(&mut held);
        }
        if !held.indices.is_empty() {
            out.push(DynDraw { skin: None, mesh: Arc::new(held), model: self.frame });
        }
        Some((out, eyes))
    }
}

/// One person's own way with every thing in town.
pub struct Hands {
    user: User,
    seed: u32,
    /// The arm in a sling while they use it, `true` for the left.
    sling: Option<bool>,
    using: Option<(usize, Using)>,
    now: Now,
    eyes: Option<Vec3>,
}

impl Hands {
    pub fn new(body: &GamePerson, seed: u32) -> Option<Self> {
        Some(Self { user: User::new(&body.person)?, seed, sling: None, using: None, now: Now::default(), eyes: None })
    }

    /// Starts on `spot` and tells how many seconds it will take.
    pub fn start(&mut self, stands: &Stands, spot: &Spot, sling: Option<bool>, stay: f32) -> f32 {
        self.sling = sling;
        let able = Able { slung: sling.map(|left| usize::from(!left)), ..self.user.able.clone() };
        let mut u = Using::new(&stands.stands[spot.stand].knack, able, self.seed);
        u.stay(stay);
        let long = u.seconds();
        self.using = Some((spot.stand, u));
        long
    }

    /// They are using the thing of `spot`, with that arm in a sling.
    pub fn is_at(&self, spot: &Spot, sling: Option<bool>) -> bool {
        self.sling == sling && self.using.as_ref().is_some_and(|(s, _)| *s == spot.stand)
    }

    /// They finish what they are at after `t` seconds; how long it all takes.
    pub fn leave(&mut self, t: f32) -> f32 {
        self.using.as_mut().map_or(t, |(_, u)| {
            u.leave(t);
            u.seconds()
        })
    }

    /// The same, but at once: what is held is put down, then they get up.
    pub fn hurry(&mut self, t: f32) -> f32 {
        self.using.as_mut().map_or(t, |(_, u)| {
            u.hurry(t);
            u.seconds()
        })
    }

    /// Between the eyes in the world, after [`Self::draws`].
    pub fn eyes(&self) -> Option<Vec3> {
        self.eyes
    }

    /// Takes the pose and held items off `stands` so the heavy part can run aside via [`HandPose::finish`].
    pub fn prepare(&mut self, stands: &Stands, spot: &Spot, t: f32, near: bool) -> Option<HandPose> {
        let Some((_, using)) = &self.using else { return None };
        using.at(t, &mut self.now);
        let spec = self.user.pose(&self.now);
        let face = near.then(|| self.user.face(&self.now));
        let (skull, turn) = self.user.skull();
        let share = (t.min(using.seconds() - t) / BLEND).clamp(0.0, 1.0);
        let share = share * share * (3.0 - 2.0 * share);
        let knack = &stands.stands[spot.stand].knack;
        let items = if near {
            knack
                .items
                .iter()
                .zip(self.user.items(&self.now))
                .filter(|(_, l): &(_, Lies)| !l.hidden)
                .map(|(item, l)| (item.name.clone(), l))
                .collect()
        } else {
            Vec::new()
        };
        let fountain = near && knack.id == "drinking fountain" && matches!(self.now.cue, Cue::Press | Cue::Swallow);
        Some(HandPose { spec, face, affect: self.now.affect, skull, turn, share, frame: spot.frame(), items, fountain, near })
    }

    /// `body` and what it holds, `t` seconds after it began at `spot`.
    /// `walks`: how the walk has them now, in the world.
    pub fn draws(&mut self, body: &mut GamePerson, stands: &Stands, spot: &Spot, t: f32, clock: f32, walks: &Laid, near: bool) -> Vec<DynDraw> {
        let Some(plan) = self.prepare(stands, spot, t, near) else { return Vec::new() };
        let Some((out, eyes)) = plan.finish(body, clock, Some(walks)) else { return Vec::new() };
        self.eyes = Some(eyes);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ai::pulls::Taste;

    fn empty_stands() -> Stands {
        Stands {
            stands: Vec::new(),
            cast: Cast::new(),
            court: None,
            band: None,
            music: None,
            soon: None,
            clock: 0.0,
            waiting: Default::default(),
            days: BTreeMap::new(),
        }
    }

    #[test]
    fn register_placed_bench_chair_bar_and_ashtray() {
        let mut stands = empty_stands();
        let mut bench_mesh = Mesh::default();
        assert!(things::placed_mesh("bench", Some(Vec3::new(1.5, 0.48, 0.45)), &mut bench_mesh));
        let bench_i = stands
            .register_placed("bench", Vec3::new(0.0, 0.0, 4.0), 0.0, Some(Vec3::new(1.5, 0.48, 0.45)), 0.9, Some(Arc::new(bench_mesh)))
            .expect("bench registered");
        let chair_i = stands
            .register_placed("chair", Vec3::new(6.0, 0.0, 0.0), 0.5, None, 0.45, None)
            .expect("chair registered");
        let bar_i = stands
            .register_placed("bar", Vec3::new(-6.0, 0.0, 0.0), 0.0, None, 1.8, None)
            .expect("bar registered");
        let ash_i = stands
            .register_placed("ashtray", Vec3::new(0.0, 0.0, -6.0), 0.0, None, 0.6, None)
            .expect("ashtray registered");
        assert!(stands.register_placed("not a real prop", Vec3::ZERO, 0.0, None, 0.5, None).is_none());

        assert_eq!(stands.stands[bench_i].knack.id, "bench");
        assert_eq!(stands.stands[bench_i].knack.spots.len(), 2);
        assert_eq!(stands.stands[chair_i].knack.id, "chair");
        assert_eq!(stands.stands[chair_i].knack.spots.len(), 1);
        assert_eq!(stands.stands[bar_i].knack.id, "bar");
        assert_eq!(stands.stands[ash_i].knack.id, "smoke break");

        // Bench & chair register REST pulls in cast.things and allow player pickup.
        let bench_thing = stands.cast.things.thing(stands.stands[bench_i].thing);
        let chair_thing = stands.cast.things.thing(stands.stands[chair_i].thing);
        assert!(bench_thing.gives.iter().any(|&(axis, w)| axis == REST && w > 0.5));
        assert!(chair_thing.gives.iter().any(|&(axis, w)| axis == REST && w > 0.5));

        let bench_enter = stands.stands[bench_i].spot(bench_i, 0).enter;
        let spot = stands.taken_by_player(bench_enter, 1.5).expect("player takes bench spot");
        assert_eq!(spot.stand, bench_i);
        stands.left(&spot);

        // Bar & ashtray enforce adult from_age(21.0) in cast.things.
        let bar_id = stands.stands[bar_i].thing;
        let ash_id = stands.stands[ash_i].thing;
        assert_eq!(stands.cast.things.thing(bar_id).from_age, 21.0);
        assert_eq!(stands.cast.things.thing(ash_id).from_age, 21.0);

        let mut pulls = Vec::new();
        stands.cast.things.pulls(Vec3::ZERO, 21.0, 17.0, &[0.5, 1.0, 1.0, 0.0], &Taste::default(), &mut pulls);
        assert!(pulls.iter().all(|d| d.thing != bar_id && d.thing != ash_id), "minor must not get bar/ashtray pulls: {pulls:?}");
        assert!(pulls.iter().any(|d| d.thing == stands.stands[bench_i].thing), "minor sees bench pull");
        assert!(pulls.iter().any(|d| d.thing == stands.stands[chair_i].thing), "minor sees chair pull");

        stands.cast.things.pulls(Vec3::ZERO, 21.0, 25.0, &[0.5, 1.0, 1.0, 0.0], &Taste::default(), &mut pulls);
        assert!(pulls.iter().any(|d| d.thing == bar_id), "adult sees bar pull");
        assert!(pulls.iter().any(|d| d.thing == ash_id), "adult sees ashtray pull");

        // Standalone bench with mesh renders through Stands::draws.
        let draws = stands.draws(Vec3::new(0.0, 1.6, 0.0), &[]);
        assert!(!draws.is_empty(), "placed bench mesh should emit a draw");
    }
}
