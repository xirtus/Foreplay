//! The hill town lives: Eris's living world ([`World`]) on the island's own streets and houses.
//!
//! Some eighty people have a home behind a real front door, a job, meals, money, sleep and each
//! other. Most of them are data. A few have a body in the [`Crowd`](super::crowd::Crowd): Eris
//! says what they do and where, and the body does it. It walks to the café and sits down, goes
//! home and is behind its door for the night; and the world waits until the body has arrived
//! ([`World::there`]).
//!
//! What cannot be seen yet: rooms. Whoever is inside a house is not drawn.

use super::brawl::{ROOM, STANCE};
use super::footpaths::Footpaths;
use super::marks::{self, Mark};
use super::rpg::nav::NavGraph;
use super::stands::{Spot, Stands};
use crate::layout::Layout;
use crate::town;
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_eris::cast::Who;
use foreplay_eris::living::land::{PlaceId, PlaceKind};
use foreplay_eris::living::life::{Act, DAY, HOUR, Id, Mode, Time};
use foreplay_eris::living::plan::{Lot, Plan, Way};
use foreplay_eris::living::story::EventId;
use foreplay_eris::living::wounds::{Blow, Care, How, Injury, Site, Wound};
use foreplay_motion::reflex::Aches;
use foreplay_eris::living::World;
use foreplay_gameplay::WorldQuery;
use foreplay_motion::duo::Place;
use foreplay_motion::knacks;

/// Houses people live in or work in; the other doors of the town stay shut.
const HOUSES: usize = 56;
/// How far from the plaza they live, metres.
const REACH: f32 = 80.0;
/// Days that went by before the game begins: friends, habits and debts have a past.
const BEFORE: Time = 14 * DAY;
/// Nobody makes the way back in time; the clock went round.
const BACK: f32 = 23.0;
/// So many hours in one step are no time to walk through.
const JUMP: f32 = 0.1;
/// Two who talk stand this far apart, metres.
const APART: f32 = 1.15;
/// Where bodies keep their spots at things, away from the numbers of the cast.
const KEEPS: Who = 1 << 24;

/// Where somebody comes in.
#[derive(Clone, Copy, Debug)]
pub struct Door {
    /// Before the threshold.
    pub at: Vec2,
    /// The way they look when they go in.
    pub yaw: f32,
}

/// What a place of the living town is on the island.
#[derive(Clone, Debug)]
struct Scene {
    door: Door,
    /// Numbers of the [`Stands`] where its guests are, out in the open.
    seats: Vec<usize>,
}

/// What a body is to do now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Aim {
    /// Inside that place, or on the way to its door.
    Inside(PlaceId),
    /// At a thing.
    At(Spot),
    /// About the plaza, as they like.
    Out,
    /// To fight with somebody: here, facing this way.
    Fights(Vec2, f32),
    /// Somebody takes them there: not on their own feet.
    Taken,
}

pub struct Lives {
    /// Per-person local terrain experiences, saved separately from packed lives.
    pub footing: foreplay_eris::footing::Footing,
    pub(super) steps: Vec<super::spatial::TownStep>,
    pub world: World,
    /// Every way through the town on foot.
    pub paths: Footpaths,
    /// Who each walker is.
    pub who: Vec<Id>,
    scenes: Vec<Scene>,
    /// The spot each walker keeps, and for which place.
    kept: Vec<Option<(PlaceId, Spot)>>,
    /// Where two can stand and talk, and which walkers do.
    chats: Vec<([usize; 2], Option<[usize; 2]>)>,
    /// Open spots on the plaza with room for a fight.
    rings: Vec<Vec2>,
    /// Who fights where.
    spots: Vec<([Id; 2], Vec2)>,
    plaza: (Vec2, f32),
    hour: f32,
    /// Seconds not yet lived.
    rest: f32,
}

impl std::fmt::Debug for Lives {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lives").field("who", &self.who).finish_non_exhaustive()
    }
}

/// The hill town for Eris, and the door of each lot.
fn plan(lay: &Layout, nav: &NavGraph, paths: &Footpaths, world: &dyn WorldQuery, bar: Option<Vec3>) -> (Plan, Vec<Door>, Vec<usize>) {
    let plaza = lay.town.plaza.xz();
    // The streets people walk.
    let near = |p: Vec2| p.distance(plaza) < lay.town.radius;
    let mut of = vec![None; nav.nodes.len()];
    let mut out = Plan { districts: vec![("the hill town".into(), 1.0)], ..Plan::default() };
    for (i, p) in nav.nodes.iter().enumerate().filter(|(_, p)| near(**p)) {
        of[i] = Some(out.junctions.len() as u32);
        out.junctions.push(*p);
    }
    for (i, next) in nav.adj.iter().enumerate() {
        for (j, _) in next.iter().filter(|(j, _)| *j as usize > i) {
            if let (Some(a), Some(b)) = (of[i], of[*j as usize]) {
                out.ways.push(Way { ends: [a, b], line: Vec::new(), limit: 4.0, width: 4.0 });
            }
        }
    }

    // Before the door, or beside the pot that stands there.
    let step = |d: &town::FrontDoor| {
        let tries = [0.0, 0.2, -0.2, 0.4, -0.4].into_iter().flat_map(|side| [0.45, 0.7].map(|out| d.at.xz() + d.out * out + d.out.perp() * side));
        let fits = |p: &Vec2| {
            let y = nav.stand_height(world, *p);
            (y - d.at.y).abs() < 0.7 && !world.blocked(Vec3::new(p.x, y, p.y), 0.2)
        };
        let at = tries.into_iter().find(fits)?;
        Some(Door { at, yaw: (-d.out.x).atan2(-d.out.y) })
    };
    let mut doors: Vec<Door> = town::front_doors(lay).iter().filter_map(step).collect();
    doors.sort_by(|a, b| a.at.distance_squared(plaza).total_cmp(&b.at.distance_squared(plaza)));
    let open = plaza + Vec2::X * 6.0;
    let mut left = HOUSES;
    doors.retain(|d| left > 0 && paths.route(open, d.at).is_some_and(|w| w.len() > 1 && w[w.len() - 2].distance(d.at) < 1.0) && { left -= 1; true });
    let mut kinds = vec![(PlaceKind::Home, String::new()); doors.len()];
    for (i, k) in kinds.iter_mut().enumerate() {
        k.1 = format!("house {}", i + 1);
    }
    // Both cafés and the bar have a house behind their tables.
    let mut takes = |at: Vec2, kind: PlaceKind, name: &str| {
        let free = (0..doors.len()).filter(|i| kinds[*i].0 == PlaceKind::Home);
        let i = free.min_by(|a, b| doors[*a].at.distance_squared(at).total_cmp(&doors[*b].at.distance_squared(at)));
        let i = i.expect("a town has more than three houses");
        kinds[i] = (kind, name.into());
        i
    };
    let seats = town::plaza_seats(lay);
    let mut firsts: Vec<usize> = Vec::new();
    for (tables, name) in seats.cafes.iter().zip(["the Lemon Tree", "the café on the corner"]) {
        let mid = tables.iter().map(|t| t.0.xz()).sum::<Vec2>() / tables.len().max(1) as f32;
        firsts.push(takes(mid, PlaceKind::Diner, name));
    }
    firsts.push(takes(bar.map_or(plaza, |b| b.xz()), PlaceKind::Bar, "the bar on the plaza"));
    let lot = |name: String, kind, at| Lot { name, kind, at, district: 0, spaces: 1 };
    out.lots = kinds.into_iter().zip(&doors).map(|((kind, name), d)| lot(name, kind, d.at)).collect();

    // The church is entered from the plaza.
    let church = lay.town.church.xz();
    let to = (plaza - church).normalize();
    let solid = |d: f32| {
        let p = church + to * d;
        world.blocked(Vec3::new(p.x, nav.stand_height(world, p), p.y), 0.3)
    };
    let front = (0..120).map(|i| i as f32 * 0.25).filter(|d| solid(*d)).fold(0.0, f32::max);
    firsts.push(doors.len());
    doors.push(Door { at: church + to * (front + 0.4), yaw: (-to.x).atan2(-to.y) });
    out.lots.push(lot("the church".into(), PlaceKind::Chapel, church + to * (front + 0.4)));
    firsts.push(doors.len());
    doors.push(Door { at: plaza + Vec2::X * 6.0, yaw: 0.0 });
    out.lots.push(lot("the plaza".into(), PlaceKind::Park, plaza + Vec2::X * 6.0));
    (out, doors, firsts)
}

impl Lives {
    /// The town at `hour`, with `n` people who get bodies. Tables, benches and places to talk
    /// come into `stands`.
    pub fn new(lay: &Layout, nav: &NavGraph, world: &dyn WorldQuery, stands: &mut Stands, n: usize, hour: f32) -> Option<Self> {
        let bar = stands.stands.iter().position(|s| s.knack.id == "bar");
        let seats = town::plaza_seats(lay);
        let plaza = (lay.town.plaza.xz(), lay.town.plaza_radius);
        let mut taken: Vec<(Vec2, f32)> = stands.stands.iter().map(|s| (s.at.xz(), s.wide)).collect();
        taken.extend(stands.band.as_ref().map(|b| (b.at.xz(), super::band::WIDE)));
        taken.extend(seats.cafes.iter().flatten().map(|t| (t.0.xz(), 1.3)));
        taken.extend(seats.benches.iter().map(|b| (b.0.xz(), 0.9)));
        let paths = Footpaths::new(plaza.0, REACH, plaza, nav, world, &taken);
        let (plan, doors, firsts) = plan(lay, nav, &paths, world, bar.map(|b| stands.stands[b].at));
        let cut = plan.cut(plan.lots.len()).into_iter().next()?;
        let mut of_lot = vec![Vec::new(); doors.len()];
        for (tables, lot) in seats.cafes.iter().zip(&firsts) {
            for (at, chairs) in tables {
                let stand = stands.find_near("cafe table", *at, 0.5).unwrap_or_else(|| {
                    let chairs = chairs.iter().map(|(p, yaw)| Place { at: *p - *at, yaw: *yaw }).collect();
                    stands.there_is(knacks::cafe_table(chairs), *at, 0.0, 0.9)
                });
                of_lot[*lot].push(stand);
            }
        }
        of_lot[firsts[2]].extend(bar);
        for (at, yaw) in &seats.benches {
            let stand = stands
                .find_near("bench", *at, 0.5)
                .or_else(|| stands.register_placed("bench", *at, *yaw, Some(Vec3::new(1.5, 0.50, 0.45)), 0.9, None))
                .unwrap_or_else(|| stands.there_is(knacks::bench(0.50, 2), *at, *yaw, 0.9));
            of_lot[firsts[4]].push(stand);
        }
        let chats = Self::room_to_talk(plaza, world, stands);
        let rings = Self::room_to_fight(plaza, world, stands);

        let scenes = cut.places.iter().map(|lot| match lot {
            Some(l) => Scene { door: doors[*l as usize], seats: of_lot[*l as usize].clone() },
            None => Scene { door: doors[0], seats: Vec::new() },
        });
        let scenes = scenes.collect();
        let mut town = World::empty(cut.land, 11);
        town.rules.keeps = Some(10);
        town.rules.closed = true;
        town.rules.outdoors = 1.0;
        town.found(0);
        town.advance(BEFORE + (hour.rem_euclid(24.0) * HOUR as f32) as Time);
        let who = Self::a_circle(&town, n);
        // For pictures: so many of them have had an accident lately.
        if let Some(hurt) = std::env::var("FP_HURT").ok().and_then(|s| s.parse::<usize>().ok()) {
            for (k, id) in who.iter().take(hurt).enumerate() {
                let (spot, hard) = [(Site::Shin, 0.55), (Site::Chest, 0.6), (Site::Shoulder, 0.52), (Site::Mouth, 0.5)][k % 4];
                town.accident(*id, Blow { how: How::RunOver, spot: Some(spot), hard });
            }
            town.advance(2 * HOUR);
        }
        // Or just these, such as `5=BrokenArm/3+BlackEye/2`: who, what, and how many days ago. They
        // have been to the clinic.
        for one in std::env::var("FP_HURT").iter().flat_map(|s| s.split(',')) {
            let Some((id, all)) = one.split_once('=').and_then(|(k, all)| Some((*who.get(k.parse::<usize>().ok()?)?, all))) else { continue };
            for part in all.split('+') {
                let (name, days) = part.split_once('/').unwrap_or((part, "1"));
                let what = Wound::ALL.iter().find(|w| format!("{w:?}") == name).unwrap_or_else(|| panic!("no wound is called {name}"));
                let days: f32 = days.parse().unwrap_or(1.0);
                let mut i = Injury::new(*what, true, town.now.saturating_sub((days * DAY as f32) as Time), 0);
                i.care = Care::Treated;
                i.bad -= (i.bad - i.stays) * (days / i.days_left().unwrap_or(f32::INFINITY)).min(1.0);
                town.who_mut(id).injuries.push(i);
            }
        }
        for id in &who {
            town.embody(*id);
        }
        // Register the player in the living town so player-attributed hits and witness reports
        // resolve to a real person instead of `None` during normal gameplay.
        town.join(0, "You", 28);
        town.stages_player();
        Some(Self { world: town, footing: Default::default(), steps: vec![Default::default(); who.len()], paths, kept: vec![None; who.len()], who, scenes, chats, rings, spots: Vec::new(), plaza, hour, rest: 0.0 })
    }

    /// Free spots on the plaza for two.
    fn room_to_talk((mid, round): (Vec2, f32), world: &dyn WorldQuery, stands: &mut Stands) -> Vec<([usize; 2], Option<[usize; 2]>)> {
        let mut out = Vec::new();
        let mut had: Vec<(Vec2, f32)> = stands.stands.iter().map(|s| (s.at.xz(), s.wide)).collect();
        had.extend(stands.band.as_ref().map(|b| (b.at.xz(), 5.0)));
        for i in 0..400 {
            let a = i as f32 * 2.399;
            let p = mid + Vec2::from_angle(a) * round * (0.40 + 0.42 * (i % 7) as f32 / 6.0);
            let y = world.height(p.x, p.y);
            let level = |k: usize| {
                let q = p + Vec2::from_angle(k as f32 * 0.785) * 0.8;
                let h = world.height(q.x, q.y);
                (h - y).abs() < 0.06 && !world.blocked(Vec3::new(q.x, h, q.y), 0.3)
            };
            if out.len() == 5 || had.iter().any(|(q, r)| q.distance(p) < r + 1.6) || !(0..8).all(level) {
                continue;
            }
            had.push((p, 1.5));
            let at = Vec3::new(p.x, y, p.y);
            out.push(([true, false].map(|first| stands.there_is(knacks::chat(APART, first), at, a, 0.0)), None));
        }
        out
    }

    /// Open spots on the plaza, clear of tables, benches and those who talk.
    fn room_to_fight((mid, round): (Vec2, f32), world: &dyn WorldQuery, stands: &Stands) -> Vec<Vec2> {
        let mut out: Vec<Vec2> = Vec::new();
        for i in 0..600 {
            let p = mid + Vec2::from_angle(i as f32 * 2.399) * round * (0.92 * ((i as f32 + 0.5) / 600.0).sqrt());
            let y = world.height(p.x, p.y);
            let level = |k: usize| {
                let q = [0, 1].map(|half| p + Self::spoke(k, half));
                q.iter().all(|q| (world.height(q.x, q.y) - y).abs() < 0.12)
            };
            let taken = stands.stands.iter().any(|s| s.at.xz().distance(p) < s.wide + ROOM + 0.3) || stands.band.as_ref().is_some_and(|b| b.at.xz().distance(p) < super::band::WIDE + ROOM);
            if !taken && out.iter().all(|o| o.distance(p) > 2.0 * ROOM) && (0..12).all(level) && Self::is_clear(p, world) {
                out.push(p);
            }
        }
        out
    }

    /// So many fights have room on the plaza at once.
    pub fn room_for_fights(&self) -> usize {
        self.rings.len()
    }

    fn spoke(k: usize, half: usize) -> Vec2 {
        Vec2::from_angle(k as f32 * 0.524) * ROOM * if half == 0 { 1.0 } else { 0.5 }
    }

    /// Nothing solid stands where two would fight round `p`, not even a thin post.
    fn is_clear(p: Vec2, world: &dyn WorldQuery) -> bool {
        let free = |q: Vec2| !world.blocked(Vec3::new(q.x, world.height(q.x, q.y), q.y), 0.65);
        free(p) && (0..12).all(|k| free(p + Self::spoke(k, 0)) && free(p + Self::spoke(k, 1)))
    }

    /// Finds everybody who has come to blows a place for it, clear of what stands there today and
    /// of `others`. Those of `begun` stay where they are.
    pub fn makes_room(&mut self, world: &dyn WorldQuery, others: &[(Vec3, f32)], begun: &[[usize; 2]]) {
        let begun = |two: &[Id; 2]| begun.iter().any(|f| f.map(|i| self.who[i]) == *two);
        let brawls = self.world.brawls();
        let away = |p: Vec2, more: f32| others.iter().all(|(at, wide)| at.xz().distance(p) > ROOM + wide + more);
        self.spots.retain(|(two, p)| brawls.iter().any(|b| b.two == *two) && (begun(two) || away(*p, 0.0)));
        for b in brawls {
            if self.spots.iter().any(|s| s.0 == b.two) {
                continue;
            }
            let from = self.scenes[b.place as usize].door.at;
            let free = self.rings.iter().filter(|p| self.spots.iter().all(|s| s.1 != **p));
            let best = free.filter(|p| away(**p, 1.0) && Self::is_clear(**p, world)).min_by(|a, b| a.distance_squared(from).total_cmp(&b.distance_squared(from)));
            if let Some(p) = best {
                self.spots.push((b.two, *p));
            }
        }
    }

    /// Which two walkers have come to blows, in the order of the world's list.
    pub fn brawls(&self) -> Vec<[usize; 2]> {
        let walker = |id: Id| self.who.iter().position(|w| *w == id);
        self.world.brawls().iter().filter_map(|b| Some([walker(b.two[0])?, walker(b.two[1])?])).collect()
    }

    /// Two walkers who are neither at home nor on the way.
    pub fn two_about(&self) -> Option<[usize; 2]> {
        let about = |i: &usize| {
            let (act, place, mode) = self.doing(*i);
            mode.is_none() && !matches!(act, Act::Sleep | Act::Heal | Act::Jail) && self.world.kind(place) != PlaceKind::Home
        };
        let mut all = (0..self.who.len()).filter(about);
        Some([all.next()?, all.next()?])
    }

    /// Where walker `i` goes for the fight they are in: "outside".
    fn ring(&self, i: usize) -> Option<(Vec2, f32)> {
        let id = self.who[i];
        let b = self.world.brawls().iter().find(|b| b.two.contains(&id))?;
        let from = self.scenes[b.place as usize].door.at;
        let mid = self.spots.iter().find(|s| s.0 == b.two)?.1;
        let out = (mid - from).normalize_or(Vec2::X).perp() * if b.two[0] == id { 1.0 } else { -1.0 };
        Some((mid + out * STANCE, (-out.x).atan2(-out.y)))
    }

    /// How strong and how bold walker `i` is in a fight, 0 to 1.
    pub fn mettle(&self, i: usize) -> (f32, f32) {
        let id = self.who[i];
        let (b, p) = (&self.world.beings[id as usize], self.world.who(id));
        let strong = 0.75 * b.health + 0.25 - (p.age as f32 - 30.0).max(0.0) * 0.012 - 0.3 * p.drunk;
        (strong.clamp(0.0, 1.0), (0.5 * p.nature.bold + 0.5 * p.nature.hot + 0.3 * p.drunk).clamp(0.0, 1.0))
    }

    /// Where it hurts walker `i`, and how much.
    pub fn aches(&self, i: usize) -> Aches {
        let mut a = Aches::default();
        for j in &self.world.who(self.who[i]).injuries {
            let k = usize::from(!j.left);
            if j.in_a_sling(self.world.now) {
                // It holds the arm there, whether it still hurts or not.
                a.shoulder[k] = 1.0;
            }
            let to = match j.what.facts().spot {
                Site::Thigh => &mut a.hip[k],
                Site::Knee => &mut a.knee[k],
                Site::Shin | Site::Foot => &mut a.foot[k],
                Site::Shoulder => &mut a.shoulder[k],
                Site::Hand => &mut a.hand[k],
                Site::Chest => &mut a.ribs[k],
                Site::Back | Site::Belly => &mut a.back,
                Site::Eye | Site::Nose | Site::Mouth | Site::Head => continue,
            };
            *to = to.max(j.bad);
        }
        a
    }

    /// Walker `i` lies in a clinic until they are well.
    pub fn is_healing(&self, i: usize) -> bool {
        let (act, place, mode) = self.doing(i);
        mode.is_none() && act == Act::Heal && self.world.kind(place) == PlaceKind::Clinic
    }

    /// What can be seen of their injuries. Days pass in quarters, so that nothing is worked out anew
    /// for every picture.
    pub fn marks(&self, i: usize) -> Vec<Mark> {
        let now = self.world.now;
        let all = self.world.who(self.who[i]).injuries.iter().flat_map(|j| marks::seen(j, now));
        all.map(|m| Mark { days: if m.days < 0.5 { (m.days * 24.0).floor() / 24.0 } else { (m.days * 4.0).floor() / 4.0 }, ..m }).collect()
    }

    /// Which arm of walker `i` hangs in a sling, `true` for the left. One at a time.
    pub fn sling(&self, i: usize) -> Option<bool> {
        let all = &self.world.who(self.who[i]).injuries;
        all.iter().find(|j| j.in_a_sling(self.world.now)).map(|j| j.left)
    }

    /// Which leg of walker `i` takes no weight, `true` for the left: they go on two crutches. Not
    /// with an arm in a sling, and not with both legs broken (GUESS: somebody would have to push them).
    pub fn crutches(&self, i: usize) -> Option<bool> {
        let mut all = self.world.who(self.who[i]).injuries.iter().filter(|j| j.on_crutches(self.world.now));
        let left = all.next()?.left;
        (self.sling(i).is_none() && all.all(|j| j.left == left)).then_some(left)
    }

    /// How ill or hurt walker `i` looks, 0 to 1.
    pub fn pale(&self, i: usize) -> f32 {
        // GUESS: nobody shows it before a third of their health is gone.
        ((0.7 - self.world.beings[self.who[i] as usize].health) / 0.5).clamp(0.0, 1.0)
    }

    /// Walker `won` has beaten `lost`; what it cost each of their health.
    /// `blows` are those that landed, on which walker.
    pub fn fought(&mut self, won: usize, lost: usize, hurts: [f32; 2], blows: &[(usize, Blow)]) {
        let mut felt = Vec::new();
        for w in [won, lost] {
            // The three hardest are what is left of it the next day.
            let mut on: Vec<Blow> = blows.iter().filter(|b| b.0 == w).map(|b| b.1).collect();
            on.sort_by(|a, b| b.hard.total_cmp(&a.hard));
            felt.extend(on.into_iter().take(3).map(|b| (self.who[w], b)));
        }
        self.world.fought(self.who[won], self.who[lost], hurts, &felt);
    }

    /// A car has hit walker `i` at `speed` metres a second; when `by_player` is true and the
    /// player exists in the living town, attributes the strike to them and returns the incident
    /// [`EventId`] so spatial witnesses record the exact collision event.
    pub fn run_over_by(&mut self, i: usize, speed: f32, by_player: bool) -> Option<EventId> {
        let &id = self.who.get(i)?;
        let by = if by_player { self.world.player_id() } else { None };
        self.world.run_over(id, speed, by)
    }

    /// A car has hit walker `i` at `speed` metres a second.
    pub fn run_over(&mut self, i: usize, speed: f32) {
        let _ = self.run_over_by(i, speed, false);
    }

    /// Walker `i` took a 3D fall with impact severity `hard`, recording a real [`How::Fall`] accident.
    pub fn fell(&mut self, i: usize, hard: f32) {
        let Some(&id) = self.who.get(i) else { return };
        self.world.accident(id, Blow::new(How::Fall, hard.clamp(0.05, 1.0)));
    }

    /// Records that walker `witness` saw `victim` harmed in 3D (optionally by the player),
    /// feeding spatial bystanders into Eris hearsay, danger memory, police reports, and rescue.
    pub fn witness_harm(
        &mut self,
        witness: usize,
        victim: usize,
        by_player: bool,
        severe: bool,
        cause: Option<EventId>,
    ) {
        let (Some(&w_id), Some(&v_id)) = (self.who.get(witness), self.who.get(victim)) else {
            return;
        };
        let by = if by_player { self.world.player_id() } else { None };
        self.world.witness_harm(w_id, v_id, by, severe, cause);
    }

    /// Whether walker `i` can get up by themselves.
    pub fn can_stand(&self, i: usize) -> bool {
        self.world.can_stand(self.who[i])
    }

    /// `n` grown people with work who know each other and live near each other.
    fn a_circle(town: &World, n: usize) -> Vec<Id> {
        let fits = |&id: &Id| {
            let p = if town.is_person(id) { town.who(id) } else { return false };
            town.beings[id as usize].alive && (19..58).contains(&p.age) && !p.pension && p.home.is_some() && p.jailed_until <= town.now
        };
        let mut left: Vec<Id> = (0..town.beings.len() as Id).filter(fits).collect();
        let mut out: Vec<Id> = Vec::new();
        while out.len() < n {
            let worth = |id: Id| {
                let p = town.who(id);
                let ties = p.ties.iter().filter(|t| out.contains(&t.who)).map(|t| t.known * (0.4 + t.like.max(0.0)));
                // Not all of them at the same work.
                let trade = |p: &foreplay_eris::living::life::Person| p.job.map(|j| town.jobs[j as usize].trade);
                let same = out.iter().filter(|o| trade(town.who(**o)) == trade(p)).count() as f32;
                let friends = p.ties.iter().filter(|t| t.friends).count() as f32;
                ties.sum::<f32>() + 0.08 * friends.min(5.0) + if p.job.is_some() { 0.5 } else { 0.0 } - 0.4 * same
            };
            let Some(best) = (0..left.len()).max_by(|a, b| worth(left[*a]).total_cmp(&worth(left[*b]))) else { break };
            out.push(left.remove(best));
        }
        out
    }

    /// Walker `i` has got this name and age.
    pub fn is_called(&mut self, i: usize, name: Option<&str>, age: Option<f32>) {
        let id = self.who[i];
        if let Some(n) = name {
            self.world.beings[id as usize].name = n.into();
        }
        if let Some(a) = age {
            self.world.who_mut(id).age = (a.round() as u32).max(18);
        }
    }

    /// The clock of the island shows `hour`, `dt` seconds after the last time. True after a jump
    /// ahead: all have lived through that time, and their bodies are to be where they are now.
    pub fn step(&mut self, dt: f32, hour: f32) -> bool {
        let on = (hour - self.hour).rem_euclid(24.0);
        self.hour = hour;
        if on > BACK {
            return false;
        }
        if on > JUMP {
            for id in &self.who {
                self.world.disembody(*id);
            }
            self.world.advance((on * HOUR as f32) as Time);
            for id in &self.who {
                self.world.embody(*id);
            }
            return true;
        }
        self.rest += on * HOUR as f32;
        if on > 0.0 && on < 0.1 && dt > 0.0 {
            // A walk takes a fitting part of the day.
            self.world.rules.pace = (on * HOUR as f32 / dt).clamp(1.0, 600.0);
        }
        let whole = self.rest as Time;
        if whole > 0 {
            self.world.advance(whole);
            self.rest -= whole as f32;
        }
        false
    }

    /// What walker `i` does, or is on the way to do, and where.
    pub fn doing(&self, i: usize) -> (Act, PlaceId, Option<Mode>) {
        let b = &self.world.beings[self.who[i] as usize];
        b.trip.as_ref().map_or((b.act, b.at, None), |t| (t.plan.act, t.plan.place, Some(t.mode)))
    }

    pub fn door(&self, place: PlaceId) -> Door {
        self.scenes[place as usize].door
    }

    /// The place walker `i` is at, or sets out from.
    pub fn at(&self, i: usize) -> PlaceId {
        self.world.beings[self.who[i] as usize].at
    }

    /// The body of walker `i` is where it was to go.
    pub fn there(&mut self, i: usize) {
        self.world.there(self.who[i]);
    }

    /// Whether `p` is on the plaza.
    pub fn on_plaza(&self, p: Vec3) -> bool {
        p.xz().distance(self.plaza.0) < 0.9 * self.plaza.1
    }

    /// Somewhere on the plaza, by two numbers from 0 to 1.
    pub fn about(&self, a: f32, b: f32) -> Vec2 {
        self.plaza.0 + Vec2::from_angle(a * std::f32::consts::TAU) * self.plaza.1 * (0.35 + 0.45 * b)
    }

    /// What the body of walker `i`, who stands at `pos`, is to do.
    pub fn aim(&mut self, i: usize, pos: Vec3, stands: &mut Stands) -> Aim {
        let (act, place, mode) = self.doing(i);
        let alive = self.world.beings[self.who[i] as usize].alive;
        if !alive || mode.is_some_and(|m| m != Mode::Walk) {
            self.lets_go(i, stands);
            return Aim::Taken;
        }
        if let Some((at, yaw)) = self.ring(i) {
            self.lets_go(i, stands);
            return Aim::Fights(at, yaw);
        }
        if let Some((for_, spot)) = self.kept[i] {
            if for_ == place && self.sits(act, place) && !self.is_chat(&spot) {
                return Aim::At(spot);
            }
            if self.is_chat(&spot) && for_ == place && self.chats.iter().any(|c| c.1.is_some_and(|w| w.contains(&i))) {
                return Aim::At(spot);
            }
            self.lets_go(i, stands);
        }
        let open_air = self.world.kind(place).open_air();
        if open_air && self.talks(i, place, stands) {
            return self.kept[i].map_or(Aim::Out, |k| Aim::At(k.1));
        }
        // On a park bench only some of the time.
        let bench = open_air && (self.world.beings[self.who[i] as usize].since / 60 + self.who[i]) % 5 < 3;
        if self.sits(act, place) && (!open_air || bench) {
            // Beside whom they came to see.
            let with = (0..self.who.len()).filter(|j| *j != i).find_map(|j| {
                let k = self.kept[j].filter(|k| k.0 == place)?;
                self.fond(i, j).then_some(k.1.enter)
            });
            let from = with.unwrap_or(pos);
            let mut all = self.scenes[place as usize].seats.clone();
            all.sort_by(|a, b| stands.stands[*a].at.distance_squared(from).total_cmp(&stands.stands[*b].at.distance_squared(from)));
            if let Some(spot) = all.into_iter().find_map(|s| stands.keep(s, KEEPS + i as Who, from)) {
                self.kept[i] = Some((place, spot));
                return Aim::At(spot);
            }
        }
        if open_air { Aim::Out } else { Aim::Inside(place) }
    }

    /// Whether what they do there is done sitting outside. Who works there goes in.
    fn sits(&self, act: Act, place: PlaceId) -> bool {
        !self.scenes[place as usize].seats.is_empty()
            && match self.world.kind(place) {
                PlaceKind::Diner => !matches!(act, Act::Work | Act::SeekWork | Act::Steal | Act::Mug | Act::Burgle | Act::Ask(_)),
                PlaceKind::Bar => matches!(act, Act::Bar | Act::Meet(_) | Act::Date(_) | Act::Circle(_) | Act::Cards | Act::Idle),
                PlaceKind::Park => matches!(act, Act::Park | Act::Idle | Act::Meet(_) | Act::Date(_)),
                _ => false,
            }
    }

    fn is_chat(&self, spot: &Spot) -> bool {
        self.chats.iter().any(|c| c.0.contains(&spot.stand))
    }

    /// Whom walker `i` stands and talks with.
    pub fn talks_with(&self, i: usize) -> Option<usize> {
        let two = self.chats.iter().filter_map(|c| c.1).find(|w| w.contains(&i))?;
        Some(two[usize::from(two[0] == i)])
    }

    fn fond(&self, i: usize, j: usize) -> bool {
        self.world.who(self.who[i]).ties.iter().any(|t| t.who == self.who[j] && t.known > 0.2 && t.like > -0.1)
    }

    /// Two who know each other, both at `place` with nothing in hand, stand together and talk.
    /// True once walker `i` is one of them.
    fn talks(&mut self, i: usize, place: PlaceId, stands: &mut Stands) -> bool {
        let free = |j: usize| {
            let b = &self.world.beings[self.who[j] as usize];
            b.alive && b.trip.is_none() && b.at == place && self.kept[j].is_none_or(|k| !self.is_chat(&k.1))
        };
        if !free(i) {
            return false;
        }
        let Some(j) = (0..self.who.len()).find(|j| *j != i && free(*j) && (self.fond(i, *j) || self.fond(*j, i))) else { return false };
        let Some(c) = self.chats.iter().position(|c| c.1.is_none()) else { return false };
        self.lets_go(j, stands);
        for (k, who) in [i, j].into_iter().enumerate() {
            let stand = self.chats[c].0[k];
            let at = stands.stands[stand].at;
            self.kept[who] = stands.keep(stand, KEEPS + who as Who, at).map(|s| (place, s));
        }
        self.chats[c].1 = Some([i, j]);
        true
    }

    /// Walker `i` keeps no spot any more; whoever talked with them is free too.
    pub fn lets_go(&mut self, i: usize, stands: &mut Stands) {
        for c in &mut self.chats {
            if let Some(two) = c.1.filter(|w| w.contains(&i)) {
                c.1 = None;
                for w in two {
                    if let Some((_, s)) = self.kept[w].take() {
                        stands.free(&s, KEEPS + w as Who);
                    }
                }
            }
        }
        if let Some((_, s)) = self.kept[i].take() {
            stands.free(&s, KEEPS + i as Who);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::crowd::Crowd;
    use super::*;
    use crate::play::world::IslandWorld;
    use std::collections::BTreeSet;

    /// A whole day of an hour: everybody with a body sleeps at home, eats, and does what they do
    /// where that is done; the workers work, some sit at the café, some talk, and nobody jumps.
    #[test]
    fn a_day_in_the_hill_town() {
        // With the pots, lamps and trees of the real game in the way (Fernbank, matching test_layout).
        let scene = crate::scene::Scene::build_level("fernbank-island");
        let lay = &scene.layout;
        IslandWorld::register_props(lay, &scene.content.instanced);
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        c.hour = 6.0;
        let t = std::time::Instant::now();
        c.live_here(lay, &world);
        println!("the town is ready after {:?}", t.elapsed());
        let l = c.lives.as_ref().unwrap();
        println!("{} doors, room for {} to talk", l.scenes.len(), 2 * l.chats.len());
        assert!(l.chats.len() >= 3);
        let n = c.walkers.len();
        let mut did = vec![BTreeSet::new(); n];
        let (mut sat, mut talked, mut out, mut walls, mut walked) = (0.0, 0.0, 0.0, 0.0, vec![0.0; n]);
        let mut last = vec![String::new(); n];
        let (mut still, mut stood) = (vec![0.0f32; n], 0);
        let dt = 1.0 / 30.0;
        for step in 0..(3600 * 30) {
            c.hour = (6.0 + step as f32 * dt / 150.0) % 24.0;
            let was: Vec<_> = c.walkers.iter().map(|w| (w.pos, w.inside)).collect();
            c.step(dt, &world, &[]);
            let taken = c.taken();
            let l = c.lives.as_ref().unwrap();
            for (i, w) in c.walkers.iter().enumerate() {
                let (act, place, mode) = l.doing(i);
                if mode.is_none() {
                    did[i].insert(format!("{act:?}").split('(').next().unwrap().to_string());
                }
                if act == Act::Sleep && mode.is_none() && w.inside.is_none() {
                    assert!(l.world.kind(place) == PlaceKind::Home, "asleep in the street");
                }
                if w.inside.is_none() {
                    out += dt;
                }
                if w.inside.is_none() && world.blocked(w.pos, 0.02) && !w.sits() {
                    walls += dt;
                    if step % 30 == 0 {
                        println!("{:5.2} h  {} is in a wall at {}, {}", c.hour, l.world.name(l.who[i]), w.pos, l.world.thinking(l.who[i]));
                    }
                }
                let busy = w.inside.is_some() || w.sits() || matches!(l.kept[i], Some((_, s)) if l.is_chat(&s));
                still[i] = if busy || was[i].0.distance(w.pos) > 0.002 { 0.0 } else { still[i] + dt };
                if (still[i] - 20.0).abs() < 0.5 * dt {
                    stood += 1;
                    println!("{:5.2} h  {} stands about at {}: {}", c.hour, l.world.name(l.who[i]), w.pos, w.doing());
                }
                if (was[i].1, w.inside) == (None, None) {
                    let d = was[i].0.xz().distance(w.pos.xz());
                    assert!(d < 0.09, "{} jumps {d} m", l.world.name(l.who[i]));
                    walked[i] += d;
                }
                let now = l.world.thinking(l.who[i]);
                if now != last[i] {
                    println!("{:5.2} h  {}: {now}", c.hour, l.world.name(l.who[i]));
                    last[i] = now;
                }
            }
            for s in taken {
                match c.stands.stands[s.stand].knack.id.as_str() {
                    "cafe table" | "bench" => sat += dt,
                    "chat" | "answer" => talked += dt,
                    _ => {}
                }
            }
        }
        println!("out {out:.0} s, sat {sat:.0} s, talked {talked:.0} s, in walls {walls:.1} s, walked {walked:.0?} m");
        assert!(stood < 4, "{stood} times somebody stood about and did nothing");
        assert!(walls < 2.0, "{walls} s inside walls");
        for d in &did {
            println!("{d:?}");
            assert!(d.contains("Sleep") && (d.contains("Eat") || d.contains("EatOut") || d.contains("Soup")), "{d:?}");
        }
        assert!(did.iter().filter(|d| d.contains("Work") || d.contains("Patrol")).count() * 2 >= n, "half of them work");
        assert!(sat > 60.0 && talked > 20.0, "sat {sat}, talked {talked}");
        assert!(walked.iter().all(|w| *w > 40.0), "{walked:?}");
    }

    #[test]
    fn run_over_by_attributes_player_and_fell_records_fall_injury() {
        use foreplay_eris::inner::Source;
        use foreplay_eris::living::story::What;

        let lay = crate::play::world::test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        c.hour = 11.0;
        c.live_here(lay, &world);
        let l = c.lives.as_mut().unwrap();
        let player_id = l.world.player_id().expect("Lives::new must register the player");
        assert_eq!(l.world.player, Some(player_id));
        assert!(!l.who.contains(&player_id), "player must not occupy an NPC walker slot");

        let victim_a = l.who[0];
        let events_before = l.world.book.events.len();
        let incident = l.run_over_by(0, 9.0, true);
        let incident_id = incident.expect("player hit must return the accident EventId");
        assert_eq!(l.world.book.events[incident_id as usize].what, What::Accident);
        let attributed = l.world.book.events[events_before..].iter().any(|e| e.who == victim_a && e.other == Some(player_id));
        assert!(attributed, "player-driven car hit must attribute player_id as perpetrator");

        let witness_idx = (2..l.who.len())
            .find(|&k| !matches!(l.world.beings[l.who[k] as usize].act, Act::Sleep | Act::Jail | Act::Heal))
            .expect("awake walker for witness_harm");
        l.witness_harm(witness_idx, 0, true, true, Some(incident_id));
        assert!(
            l.world.who(l.who[witness_idx]).hearsay.list.iter().any(|w| {
                w.source == Source::Saw && w.about == player_id && w.event == incident_id
            }),
            "witness must record the explicit collision incident event against the player"
        );

        let victim_b = l.who[1];
        let events_before_b = l.world.book.events.len();
        l.run_over(1, 9.0);
        let unattributed = l.world.book.events[events_before_b..].iter().any(|e| e.who == victim_b && e.other.is_none());
        assert!(unattributed, "non-player car hit must keep perpetrator None");

        let victim_c = l.who[2];
        let injuries_before = l.world.who(victim_c).injuries.len();
        l.fell(2, 0.35);
        assert!(l.world.who(victim_c).injuries.len() > injuries_before, "fell() must record a How::Fall injury");
    }
}
