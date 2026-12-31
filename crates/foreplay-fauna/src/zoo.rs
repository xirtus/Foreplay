//! Every animal by its name, grown and moving, in one call.
//!
//! ```no_run
//! let giraffe = foreplay_fauna::zoo::called("giraffe").unwrap().grow(&Default::default());
//! std::fs::write("giraffe.glb", giraffe.glb()).unwrap();
//! ```
//!
//! This is the quick way in. A game that wants its animals to look where they
//! go, plant their feet on a slope and flee takes the kinds themselves and
//! steps their walkers, swimmers and flights: see the crate.

use crate::flesh::Body;
use crate::glb::{Clip, Joints};
use crate::moon_jelly::Clear;
use crate::plan::Plan;
use crate::seabird::Kind as Bird;
use crate::wing::Flight;
use crate::wink::Wink;
use crate::*;
use bevy_math::{Quat, Vec3, vec3};

/// Where an animal is at home.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Home {
    Land,
    Air,
    Sea,
    Shore,
    /// What creeps, crawls and buzzes.
    Small,
}

/// How far we are with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Ready,
    /// It can be grown, but its shape is still being worked on.
    Growing,
}

/// One kind in the catalogue.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    /// What to call it by.
    pub name: &'static str,
    pub common: &'static str,
    pub latin: &'static str,
    pub home: Home,
    pub state: State,
    /// It has a coat of long hair.
    pub furry: bool,
    make: Make,
}

#[derive(Clone, Copy, Debug)]
enum Make {
    /// On four legs.
    Walks(fn(u64) -> Plan),
    /// Everything else. It is given the number of its locks of hair.
    Own(fn(usize) -> Animal),
}

/// Which one of a kind, and how finely it is made.
#[derive(Clone, Copy, Debug)]
pub struct Want {
    /// No two seeds of a four-legged animal are the same.
    pub seed: u64,
    /// Locks of hair as triangles: 0 for bare skin in the colours of the coat.
    /// `None` is what suits the kind: 40,000 for a bear, none for a zebra,
    /// whose hair is too short to be seen.
    pub locks: Option<usize>,
    /// 1 for close by; a four-legged animal at 0.5 has a quarter of the skin's
    /// triangles.
    pub detail: f32,
}

impl Default for Want {
    fn default() -> Self {
        Self {
            seed: 1,
            locks: None,
            detail: 1.0,
        }
    }
}

/// A grown animal, how it stands and how it moves. Metres, y up, it faces +z.
#[derive(Clone, Debug)]
pub struct Animal {
    pub name: &'static str,
    pub body: Body,
    /// What light goes through, on the same bones: a bee's wings.
    pub clear: Option<Clear>,
    pub stands: Joints,
    pub clips: Vec<Clip>,
}

impl Animal {
    fn new(body: Body, clips: Vec<Clip>) -> Self {
        let stands = clips.first().map_or_else(
            || body.rest.iter().map(|&p| (Quat::IDENTITY, p)).collect(),
            |c| c.frames[0].clone(),
        );
        Self {
            name: "",
            body,
            clear: None,
            stands,
            clips,
        }
    }

    /// One `.glb` file with skin, bones, eyes and movements.
    #[must_use]
    pub fn glb(&self) -> Vec<u8> {
        glb::write(
            self.name,
            &self.body,
            self.clear.as_ref(),
            &self.stands,
            &self.clips,
        )
    }
}

impl Entry {
    /// Grows one and teaches it to move.
    #[must_use]
    pub fn grow(&self, want: &Want) -> Animal {
        let locks = want.locks.unwrap_or(if self.furry { 40_000 } else { 0 });
        let animal = match self.make {
            Make::Walks(plan) => walks(&plan(want.seed), locks, want.detail),
            Make::Own(make) => make(locks),
        };
        Animal {
            name: self.name,
            ..animal
        }
    }
}

/// The kind of this name.
#[must_use]
pub fn called(name: &str) -> Option<&'static Entry> {
    ALL.iter().find(|e| e.name == name)
}

const AHEAD: Vec3 = vec3(0.0, 0.0, 1.0e4);

fn walks(plan: &Plan, locks: usize, detail: f32) -> Animal {
    // A mouse's paws are lost at a deer's coarseness.
    let cell = 0.0055 * (plan.hip / 0.5).clamp(0.05, 2.2);
    // Those that creep are long for their legs.
    let cell = crate::herp::called(plan.name).map_or(cell, |k| {
        let [low, high] = k.room();
        (high - low).max_element() / 360.0
    });
    let mut body = plan.grow(cell / detail.max(0.05));
    if locks > 0 {
        body = body.furred(locks);
    }
    let pace = (plan.hip / 0.85).min(1.0).sqrt();
    let film = |name, speed: f32| {
        let mut one = Walker::new(plan, Vec3::ZERO, 0.0);
        let want = Intent::go(speed);
        for _ in 0..1600 {
            one.step(0.005, &want, |_| 0.0);
        }
        let mut wait = 0;
        while speed > 0.0 && one.phase > 0.02 && wait < 4000 {
            one.step(0.001, &want, |_| 0.0);
            wait += 1;
        }
        let round = if speed > 0.0 {
            one.stride() / one.speed.max(0.01)
        } else {
            4.0
        };
        // Whole steps, for at least a second.
        let round = round * (1.0 / round).ceil().max(1.0);
        Clip::film(name, round, move |dt| {
            let now = one.pose();
            one.step(dt, &want, |_| 0.0);
            now
        })
    };
    let top = plan.top();
    let mut clips = vec![
        film("stand", 0.0),
        film("walk", (1.25 * pace).min(0.4 * top)),
    ];
    for (name, speed) in [("trot", 3.2 * pace), ("run", 9.0 * pace)] {
        let speed = speed.min(top);
        if speed > 1.5 * clips[clips.len() - 1].speed {
            clips.push(film(name, speed));
        }
    }
    if let Some(way) = crate::herp::called(plan.name).and_then(crate::herp::Kind::water) {
        for (name, hurry) in [("swim", false), ("hurry", true)] {
            let mut one = crate::herp::swims::Eft::new(plan, way, Vec3::ZERO, 0.0);
            for _ in 0..800 {
                one.step(0.01, AHEAD, hurry);
            }
            clips.push(Clip::film(name, 6.0, move |dt| {
                let now = one.pose();
                one.step(dt, AHEAD, hurry);
                now
            }));
        }
    }
    Animal::new(body, clips)
}

/// Swims straight on, at its ease and in haste.
macro_rules! swims {
    ($body:expr, $swimmer:expr) => {
        Make::Own(|_| {
            let film = |name, hurry: bool| {
                let mut one = $swimmer(Vec3::ZERO, 0.0, 0.0);
                for _ in 0..800 {
                    one.step(0.01, AHEAD, hurry);
                }
                Clip::film(name, 6.0, move |dt| {
                    let now = one.pose();
                    one.step(dt, AHEAD, hurry);
                    now
                })
            };
            Animal::new($body, vec![film("swim", false), film("hurry", true)])
        })
    };
}

/// How far the bill is open `t` seconds into a call of four caws. The times are
/// an estimate.
fn cawing(t: f32) -> f32 {
    let s = (t - 0.6) / 0.62;
    if (0.0..4.0).contains(&s) { 0.8 * (std::f32::consts::PI * (s.fract() / 0.6).min(1.0)).sin() } else { 0.0 }
}

/// With lids, and blinking in all it does.
fn winking(body: Body, mut clips: Vec<Clip>) -> Animal {
    let body = body.with_face();
    let head = body.eyes[0].bone;
    for (i, clip) in clips.iter_mut().enumerate() {
        let (dt, mut eyes) = (1.0 / clip.rate, Wink::default());
        let mut was = clip.frames[0][head].0;
        for (k, f) in clip.frames.iter_mut().enumerate() {
            let now = f[head].0;
            eyes.step(dt, 0.0, was.angle_between(now) / dt, i as f32);
            was = now;
            let pose = Pose { joints: std::mem::take(f), stream: Vec3::ZERO, effort: Effort::default() };
            *f = pose.with_face(&body, &eyes, if clip.name == "call" { cawing(k as f32 * dt) } else { 0.0 }).joints;
        }
        // The last is the first again.
        let last = clip.frames.len() - 1;
        clip.frames[last] = clip.frames[0].clone();
    }
    Animal::new(body, clips)
}

fn flown(flight: fn(Vec3, f32, f32) -> Flight) -> Vec<Clip> {
    fly(&|| flight(Vec3::ZERO, 0.0, 0.0))
}

/// Straight on through calm air, beating its wings and on still ones.
fn fly(flight: &dyn Fn() -> Flight) -> Vec<Clip> {
    [("fly", 1.0, 4.0), ("glide", 0.0, 4.0)]
        .map(|(name, work, seconds)| {
            let mut one = flight();
            let mut on = move |dt: f32| {
                let now = one.pose();
                let to = one.at + Vec3::Z * one.manner.speed * dt;
                one.carry(dt, to, work, 0.0);
                now
            };
            for _ in 0..600 {
                on(0.01);
            }
            Clip::film(name, seconds, on)
        })
        .to_vec()
}

fn flies(kind: &'static Bird) -> Animal {
    winking(kind.grow(), fly(&|| kind.flight(Vec3::ZERO, 0.0, 0.0)))
}

/// On its feet, with its wings shut.
fn perches(kind: &'static Bird) -> Animal {
    let film = |name, seconds, goal: Option<Vec3>| {
        let mut one = seabird_life::Perch::new(kind, Vec3::ZERO, 0.0, 0.0);
        one.goal = goal;
        let mut on = move |dt| {
            let now = one.pose();
            one.step(dt, |_| 0.0, |_| -9.0);
            now
        };
        for _ in 0..300 {
            on(0.01);
        }
        Clip::film(name, seconds, on)
    };
    Animal::new(
        kind.standing(),
        vec![film("stand", 6.0, None), film("walk", 4.0, Some(AHEAD))],
    )
}

fn penguin(kind: &'static Bird) -> Animal {
    use crate::penguin::{Penguin, Wish};
    let film = |name, wish: Wish, sea: f32, start: Vec3| {
        let mut one = Penguin::new(kind, start, 0.0, 0.0);
        one.wish = wish;
        let ground = if sea > 0.0 { -50.0 } else { 0.0 };
        let mut on = move |dt| {
            let now = one.pose();
            one.step(dt, |_| ground, |_| sea);
            now
        };
        for _ in 0..800 {
            on(0.01);
        }
        Clip::film(name, 5.0, on)
    };
    let clips = vec![
        film("stand", Wish::Stand, -9.0, Vec3::ZERO),
        film("walk", Wish::Walk { to: AHEAD }, -9.0, Vec3::ZERO),
        film("slide", Wish::Slide { to: AHEAD }, -9.0, Vec3::ZERO),
    ];
    Animal::new(kind.standing(), clips)
}

fn ostrich_() -> Animal {
    use crate::ostrich::{Strider, Wish};
    let film = |name, wish: Wish, seconds| {
        let mut one = Strider::new(Vec3::ZERO, 0.0, 0.0);
        one.wish = wish;
        let mut on = move |dt| {
            let now = one.pose();
            one.step(dt, |_| 0.0);
            now
        };
        for _ in 0..1200 {
            on(0.01);
        }
        Clip::film(name, seconds, on)
    };
    let clips = vec![
        film("stand", Wish::Stand, 6.0),
        film("graze", Wish::Graze, 5.0),
        film(
            "walk",
            Wish::Go {
                to: AHEAD,
                pace: 1.3,
            },
            4.0,
        ),
        film(
            "run",
            Wish::Go {
                to: AHEAD,
                pace: 12.0,
            },
            3.0,
        ),
    ];
    winking(ostrich::grow(), clips)
}

/// Seals: under water, and over land on their bellies.
fn seal_(kind: seal::Kind, coat: &seal::Coat) -> Animal {
    use crate::seal_life::{Diver, Frame, Hauler};
    let frame = Frame::new(kind);
    let far = bevy_math::vec2(AHEAD.x, AHEAD.z);
    let mut one = Hauler::new(&frame, bevy_math::Vec2::ZERO, 0.0, 0.0);
    let haul = Clip::film("haul", 5.0, |dt| {
        let now = one.pose(|_| 0.0);
        one.step(dt, far, false);
        now
    });
    let mut one = Diver::new(&frame, Vec3::ZERO, 0.0, 0.0);
    for _ in 0..600 {
        one.step(0.01, AHEAD, false);
    }
    let swim = Clip::film("swim", 5.0, |dt| {
        let now = one.pose();
        one.step(dt, AHEAD, false);
        now
    });
    Animal::new(frame.grow(coat), vec![haul, swim])
}

fn sea_lion_() -> Animal {
    use crate::sea_lion_life::{Glider, Walker};
    let frame = seal_life::Frame::new(sea_lion::LION);
    let far = bevy_math::vec2(AHEAD.x, AHEAD.z);
    let mut one = Walker::new(&frame, bevy_math::Vec2::ZERO, 0.0, 0.0);
    for _ in 0..500 {
        one.step(0.01, far, false);
    }
    let walk = Clip::film("walk", 4.0, |dt| {
        let now = one.pose(|_| 0.0);
        one.step(dt, far, false);
        now
    });
    let mut one = Glider::new(&frame, Vec3::ZERO, 0.0, 0.0);
    for _ in 0..600 {
        one.step(0.01, AHEAD, false);
    }
    let swim = Clip::film("swim", 5.0, |dt| {
        let now = one.pose();
        one.step(dt, AHEAD, false);
        now
    });
    Animal::new(frame.grow(&sea_lion::TAWNY), vec![walk, swim])
}

fn otter(locks: usize) -> Animal {
    let film = |name, seconds, place: Vec3| {
        let mut one = sea_otter::Raft::new(Vec3::ZERO, 0.0, 0.0);
        for _ in 0..500 {
            one.step(0.01, place, |_| 0.0);
        }
        Clip::film(name, seconds, move |dt| {
            let now = one.pose();
            one.step(dt, place, |_| 0.0);
            now
        })
    };
    Animal::new(
        sea_otter::grow(locks),
        vec![film("float", 6.0, Vec3::ZERO), film("paddle", 4.0, AHEAD)],
    )
}

fn owl_() -> Animal {
    let mut one = owl::Watch::new(Vec3::ZERO, 0.0, 0.0);
    let watch = Clip::film("watch", 8.0, move |dt| {
        let now = one.pose();
        one.step(dt);
        now
    });
    Animal::new(owl::sit(), vec![watch])
}

fn crow_() -> Animal {
    let film = |name, goal: Option<Vec3>, picks| {
        let mut one = crow::Walk::new(Vec3::ZERO, 0.0, 0.0);
        one.goal = goal;
        if goal.is_some() {
            for _ in 0..300 {
                one.step(0.01, |_| 0.0);
            }
        }
        one.pick(picks);
        Clip::film(name, 4.0, move |dt| {
            let now = one.pose();
            one.step(dt, |_| 0.0);
            now
        })
    };
    let clips = vec![
        film("stand", None, 0),
        film("walk", Some(AHEAD), 0),
        film("pick", None, 3),
        film("call", None, 0),
    ];
    winking(crow::stand(), clips)
}

fn hummingbird_(kind: hummingbird::Kind) -> Animal {
    let mut one = hummingbird::Hover::new(Vec3::ZERO, 0.0, 0.0);
    // 42 beats a second are more than thirty pictures show: here one takes a
    // fifth of a second.
    let slow = 5.0 / hummingbird::RATE;
    let hover = Clip::film("hover-slowed", 2.0, move |dt| {
        let now = one.pose();
        one.step(dt * slow, Vec3::ZERO, Vec3::Z);
        now
    });
    winking(hummingbird::grow(kind), vec![hover])
}

fn butterfly_(kind: butterfly::Kind) -> Animal {
    let film = |name, place: Vec3, sit| {
        let mut one = butterfly::Flutter::new(kind, Vec3::ZERO, 0.0, 0.0);
        for _ in 0..400 {
            one.step(0.01, place, sit);
        }
        // It strays on its way, up and down and sideways: that is for a game,
        // which carries it along by `Flutter::at`.
        let from = one.at;
        let mut clip = Clip::film(name, 4.0, |dt| {
            let mut now = one.pose();
            now.joints.iter_mut().for_each(|j| j.1 -= one.at);
            one.step(dt, place, sit);
            now
        });
        // It ran on for the lead back into the beginning.
        clip.speed = one.at.distance(from) / 4.4;
        clip
    };
    Animal::new(
        butterfly::grow(kind),
        vec![film("sit", Vec3::ZERO, true), film("flutter", AHEAD, false)],
    )
}

fn bee() -> Animal {
    let (body, wings) = honey_bee::grow();
    let mut one = honey_bee::Buzz::new(Vec3::ZERO, 0.0, 0.0);
    for _ in 0..400 {
        one.step(0.01, Vec3::ZERO, true);
    }
    let sit = Clip::film("sit", 4.0, move |dt| {
        let now = one.pose();
        one.step(dt, Vec3::ZERO, true);
        now
    });
    Animal {
        clear: Some(wings),
        ..Animal::new(body, vec![sit])
    }
}

fn jelly_() -> Animal {
    let clear = moon_jelly::grow();
    let mut one = moon_jelly::Pulse::new(Vec3::ZERO, Quat::IDENTITY, 0.0);
    let up = Vec3::Y * 1.0e4;
    for _ in 0..600 {
        one.step(0.01, up);
    }
    let pulse = Clip::film("pulse", 6.0, move |dt| {
        let now = one.pose();
        one.step(dt, up);
        now
    });
    let bones = Body {
        vertices: Vec::new(),
        indices: Vec::new(),
        eyes: Vec::new(),
        ..clear.body.clone()
    };
    Animal {
        clear: Some(clear),
        ..Animal::new(bones, vec![pulse])
    }
}

/// An ape or a monkey in the stance of its kind. It has no walker yet.
fn primate_(name: &str, locks: usize) -> Animal {
    let kind = primate::called(name).expect("a primate");
    let rig = primate::game::Rig::new(kind);
    let stands = rig.pose(&(kind.stands)(&rig.build)).joints;
    Animal {
        stands,
        ..Animal::new(kind.grow(1.0, locks), Vec::new())
    }
}

/// A snake that winds along the ground. The wave is a plain one, not measured.
fn snake_(name: &str) -> Animal {
    use crate::decapod::Near;
    use crate::snake::{
        Spine,
        head::{Gape, Head},
    };
    let plan = snake::called(name).expect("a snake");
    let head = Head::new(plan);
    let count = 241;
    let step = plan.long / (count - 1) as f32;
    // Along a wave laid down on the ground, by the length of the way.
    let wave = plan.long / 2.6;
    let high = 0.16 * wave;
    let fine = 4000;
    let mut way = vec![(0.0f32, Vec3::ZERO)];
    for i in 1..=fine {
        let z = i as f32 / fine as f32 * 3.0 * plan.long;
        let p = vec3((z / wave * std::f32::consts::TAU).sin() * high, 0.0, z);
        let (s, q) = way[i - 1];
        way.push((s + p.distance(q), p));
    }
    let on = move |s: f32| {
        let i = way.partition_point(|w| w.0 < s).clamp(1, way.len() - 1);
        let (a, b) = (&way[i - 1], &way[i]);
        a.1.lerp(b.1, (s - a.0) / (b.0 - a.0))
    };
    let mut gone = 1.05 * plan.long;
    // The length of one wave of the way in three seconds.
    let speed = wave * 1.23 / 3.0;
    let mut time = 0.0f32;
    let winds = Clip::film("wind", 3.0, move |dt| {
        let at = (0..count)
            .map(|i| {
                let s = i as f32 * step;
                on(gone - s) + Vec3::Y * plan.size(s).z
            })
            .collect();
        let gape = Gape {
            tongue: (time * 6.3).sin().max(0.0),
            time,
            ..Gape::default()
        };
        let now = Spine::over(at, step).pose_with(&head, &gape, 0.0);
        gone += speed * dt;
        time += dt;
        now
    });
    Animal::new(plan.grow(Near::Close), vec![winds])
}

fn spider_(name: &str) -> Animal {
    let plan = spider::called(name).expect("a spider");
    let stands = plan.pose(&spider::Hold::at_ease(plan, &|_, _| 0.0)).joints;
    Animal {
        stands,
        ..Animal::new(plan.grow(decapod::Near::Close), Vec::new())
    }
}

fn bug_(name: &str) -> Animal {
    let plan = bug::called(name).expect("a small one");
    let (what, long) = match plan.way {
        bug::Way::Steps(_, long, _) => ("walk", long),
        bug::Way::Rows(_, long) => ("skate", long),
        bug::Way::Flaps(_, long) => ("fly", long),
    };
    let mut time = 0.0;
    let goes = Clip::film(what, 12.0 * long, move |dt| {
        let now = plan.pose(&plan.goes(time));
        time += dt;
        now
    });
    Animal {
        stands: plan.pose(&bug::Hold::default()).joints,
        ..Animal::new(plan.grow(decapod::Near::Close), vec![goes])
    }
}

fn bat_(locks: usize) -> Animal {
    let plan = Plan::bat(1);
    let mut body = plan.grow(0.0009);
    if locks > 0 {
        body = body.furred(locks);
    }
    // It shuts its wings, rests, and spreads them again.
    let (mut time, rests) = (0.0f32, plan.clone());
    let fold = Clip::film("fold", 6.0, move |dt| {
        let much = (time - 0.5).clamp(0.0, 1.0) - (time - 4.5).clamp(0.0, 1.0);
        time = (time + dt) % 6.0;
        crate::herp::wing::folded(&rests, much * much * (3.0 - 2.0 * much))
    });
    // About eleven strokes a second.
    let mut beat = 0.0;
    let fly = Clip::film("fly", 12.0 / 11.0, move |dt| {
        let now = crate::herp::furred::stroke(&plan, beat);
        beat = (beat + 11.0 * dt).fract();
        now
    });
    Animal::new(body, vec![fly, fold])
}

fn crawls(name: &str) -> Animal {
    let plan = decapod::called(name).expect("one with ten legs");
    let film = |name, seconds, place: Vec3| {
        let mut one = decapod::Crawler::new(plan, Vec3::ZERO, 0.0, 0.0);
        for _ in 0..400 {
            one.step(0.01, place, false);
        }
        Clip::film(name, seconds, move |dt| {
            let now = one.pose(&|_, _| 0.0);
            one.step(dt, place, false);
            now
        })
    };
    let to = if plan.sideways {
        Vec3::X * 1.0e4
    } else {
        AHEAD
    };
    Animal::new(
        plan.grow(decapod::Near::Close),
        vec![film("stand", 4.0, Vec3::ZERO), film("walk", 4.0, to)],
    )
}

fn creeps(name: &str) -> Animal {
    let kind = tide::called(name).expect("one of the tide pools");
    let film = Clip::film("sway", 6.0, {
        let mut time = 0.0;
        move |dt| {
            time += dt;
            kind.lie(Vec3::ZERO, 0.0, time, &|_, _| 0.0)
        }
    });
    Animal::new(kind.body(1.0), vec![film])
}

use self::Home::{Air, Land, Sea, Shore, Small};
use self::Make::{Own, Walks};
use self::State::{Growing, Ready};

const fn is(
    name: &'static str,
    common: &'static str,
    latin: &'static str,
    home: Home,
    state: State,
    make: Make,
) -> Entry {
    Entry {
        name,
        common,
        latin,
        home,
        state,
        furry: false,
        make,
    }
}

impl Entry {
    const fn furry(self) -> Self {
        Self {
            furry: true,
            ..self
        }
    }
}

macro_rules! fish {
    ($name:literal, $common:literal, $latin:literal) => {
        is(
            $name,
            $common,
            $latin,
            Sea,
            Ready,
            swims!(
                bony::called($name).expect("a fish").grow(bony::Near::Close),
                |at, yaw, time| bony::called($name).expect("a fish").swimmer(at, yaw, time)
            ),
        )
    };
}

macro_rules! ape {
    ($name:literal, $common:literal, $latin:literal) => {
        is(
            $name,
            $common,
            $latin,
            Land,
            Ready,
            Own(|locks| primate_($name, locks)),
        )
        .furry()
    };
}

/// The catalogue. A new animal is one more line here.
#[rustfmt::skip]
pub static ALL: &[Entry] = &[
    is("elephant", "savanna elephant", "Loxodonta africana", Land, Ready, Walks(Plan::elephant)),
    is("giraffe", "Masai giraffe", "Giraffa tippelskirchi", Land, Ready, Walks(Plan::giraffe)),
    is("hippo", "hippopotamus", "Hippopotamus amphibius", Land, Ready, Walks(Plan::hippo)),
    is("wildebeest", "blue wildebeest", "Connochaetes taurinus", Land, Ready, Walks(Plan::wildebeest)),
    is("bighorn", "bighorn ram", "Ovis canadensis", Land, Growing, Walks(Plan::bighorn)),
    is("llama", "llama", "Lama glama", Land, Growing, Walks(Plan::llama)),
    is("gazelle", "Thomson's gazelle", "Eudorcas thomsonii", Land, Growing, Walks(Plan::gazelle)),
    is("zebra", "plains zebra", "Equus quagga", Land, Ready, Walks(Plan::zebra)),
    is("crocodile", "Nile crocodile", "Crocodylus niloticus", Land, Ready, Walks(Plan::crocodile)),
    is("komodo", "Komodo dragon", "Varanus komodoensis", Land, Ready, Walks(Plan::komodo)),
    is("axolotl", "axolotl", "Ambystoma mexicanum", Shore, Ready, Walks(Plan::axolotl)),
    is("bullfrog", "American bullfrog", "Lithobates catesbeianus", Shore, Ready, Walks(Plan::bullfrog)),
    is("toad", "American toad", "Anaxyrus americanus", Land, Ready, Walks(Plan::toad)),
    is("tortoise", "desert tortoise", "Gopherus agassizii", Land, Ready, Walks(Plan::tortoise)),
    is("platypus", "platypus", "Ornithorhynchus anatinus", Shore, Ready, Walks(Plan::platypus)).furry(),
    is("pangolin", "ground pangolin", "Smutsia temminckii", Land, Ready, Walks(Plan::pangolin)),
    is("bat", "big brown bat", "Eptesicus fuscus", Air, Ready, Own(bat_)),
    is("alligator", "American alligator", "Alligator mississippiensis", Land, Ready, Walks(Plan::alligator)),
    is("horse", "riding horse", "Equus caballus", Land, Ready, Walks(Plan::horse)),
    is("bear", "brown bear", "Ursus arctos", Land, Ready, Walks(Plan::bear)).furry(),
    is("polar-bear", "polar bear", "Ursus maritimus", Land, Growing, Walks(Plan::polar_bear)).furry(),
    is("raccoon", "raccoon", "Procyon lotor", Land, Ready, Walks(Plan::raccoon)).furry(),
    is("mouse", "house mouse", "Mus musculus", Land, Ready, Walks(Plan::mouse)).furry(),
    is("rat", "brown rat", "Rattus norvegicus", Land, Ready, Walks(Plan::rat)).furry(),
    is("hare", "snowshoe hare in summer", "Lepus americanus", Land, Ready, Walks(|s| Plan::hare(s, 0.0))).furry(),
    is("snow-hare", "snowshoe hare in winter", "Lepus americanus", Land, Ready, Walks(|s| Plan::hare(s, 1.0))).furry(),
    is("squirrel", "American red squirrel", "Tamiasciurus hudsonicus", Land, Ready, Walks(Plan::squirrel)).furry(),
    is("camel", "dromedary", "Camelus dromedarius", Land, Growing, Walks(Plan::camel)).furry(),
    is("wolf", "grey wolf", "Canis lupus", Land, Growing, Walks(Plan::wolf)).furry(),
    is("lean-wolf", "lean grey wolf", "Canis lupus", Land, Growing, Walks(|s| Plan::wolf_lean(s, false))).furry(),
    is("fox", "red fox", "Vulpes vulpes", Land, Growing, Walks(Plan::fox)).furry(),
    is("lean-fox", "lean red fox", "Vulpes vulpes", Land, Growing, Walks(Plan::fox_lean)).furry(),
    is("lean-coyote", "lean coyote", "Canis latrans", Land, Growing, Walks(Plan::coyote_lean)).furry(),
    is("coyote", "coyote", "Canis latrans", Land, Growing, Walks(Plan::coyote)).furry(),
    is("hyena", "spotted hyena", "Crocuta crocuta", Land, Growing, Walks(Plan::hyena)).furry(),
    is("deer", "white-tailed deer", "Odocoileus virginianus", Land, Growing, Walks(Plan::deer)).furry(),
    is("stag", "red deer stag", "Cervus elaphus", Land, Growing, Walks(Plan::stag)).furry(),
    is("elk", "elk", "Cervus canadensis", Land, Growing, Walks(Plan::elk)).furry(),
    is("lion", "lion", "Panthera leo", Land, Growing, Walks(Plan::lion)).furry(),
    is("lioness", "lioness", "Panthera leo", Land, Growing, Walks(Plan::lioness)).furry(),
    is("tiger", "tiger", "Panthera tigris", Land, Growing, Walks(Plan::tiger)).furry(),
    is("white-tiger", "white tiger", "Panthera tigris", Land, Growing, Walks(Plan::white_tiger)).furry(),
    is("leopard", "leopard", "Panthera pardus", Land, Growing, Walks(Plan::leopard)).furry(),
    is("puma", "mountain lion", "Puma concolor", Land, Growing, Walks(Plan::puma)).furry(),
    is("lynx", "Canada lynx", "Lynx canadensis", Land, Growing, Walks(Plan::lynx)).furry(),
    is("bobcat", "bobcat", "Lynx rufus", Land, Growing, Walks(Plan::bobcat)).furry(),
    is("cat", "house cat", "Felis catus", Land, Growing, Walks(|s| Plan::house_cat(&(&house::SHORTHAIR).into(), s))).furry(),
    is("labrador", "Labrador", "Canis familiaris", Land, Growing, Walks(Plan::labrador)).furry(),
    is("german-shepherd", "German shepherd", "Canis familiaris", Land, Growing, Walks(Plan::german_shepherd)).furry(),
    is("husky", "husky", "Canis familiaris", Land, Growing, Walks(Plan::husky)).furry(),
    is("dachshund", "dachshund", "Canis familiaris", Land, Growing, Walks(Plan::dachshund)).furry(),
    is("greyhound", "greyhound", "Canis familiaris", Land, Growing, Walks(Plan::greyhound)).furry(),
    is("bulldog", "bulldog", "Canis familiaris", Land, Growing, Walks(Plan::bulldog)).furry(),
    is("cow", "cow", "Bos taurus", Land, Growing, Walks(Plan::cow)),
    is("pig", "pig", "Sus domesticus", Land, Growing, Walks(Plan::pig)),
    is("boar", "wild boar", "Sus scrofa", Land, Growing, Walks(Plan::boar)).furry(),
    is("bison", "American bison", "Bison bison", Land, Growing, Walks(Plan::bison)).furry(),
    is("buffalo", "African buffalo", "Syncerus caffer", Land, Growing, Walks(Plan::buffalo)),
    ape!("gorilla", "mountain gorilla", "Gorilla beringei"),
    ape!("chimpanzee", "chimpanzee", "Pan troglodytes"),
    ape!("orangutan", "Sumatran orangutan", "Pongo abelii"),
    ape!("gibbon", "white-handed gibbon", "Hylobates lar"),
    ape!("mandrill", "mandrill", "Mandrillus sphinx"),
    ape!("macaque", "Japanese macaque", "Macaca fuscata"),
    ape!("capuchin", "white-faced capuchin", "Cebus capucinus"),
    is("ostrich", "ostrich", "Struthio camelus", Land, Ready, Own(|_| ostrich_())),
    is("macaw", "scarlet macaw", "Ara macao", Air, Ready, Own(|_| winking(macaw::grow(), flown(macaw::flight)))),
    is("toucan", "keel-billed toucan", "Ramphastos sulfuratus", Air, Ready, Own(|_| winking(toucan::grow(), flown(toucan::flight)))),
    is("flamingo", "American flamingo", "Phoenicopterus ruber", Air, Ready, Own(|_| winking(flamingo::grow(), flown(flamingo::flight)))),
    is("condor", "California condor", "Gymnogyps californianus", Air, Ready, Own(|_| winking(condor::grow(), flown(condor::flight)))),
    is("owl", "great horned owl in flight", "Bubo virginianus", Air, Ready, Own(|_| winking(owl::grow(), flown(owl::flight)))),
    is("owl-sitting", "great horned owl", "Bubo virginianus", Air, Ready, Own(|_| owl_())),
    is("crow", "American crow in flight", "Corvus brachyrhynchos", Air, Ready, Own(|_| winking(crow::grow(), flown(crow::flight)))),
    is("crow-standing", "American crow", "Corvus brachyrhynchos", Air, Ready, Own(|_| crow_())),
    is("eagle", "golden eagle in flight", "Aquila chrysaetos", Air, Ready, Own(|_| flies(&eagle::GOLDEN))),
    is("eagle-standing", "golden eagle", "Aquila chrysaetos", Air, Ready, Own(|_| perches(&eagle::GOLDEN))),
    is("crane", "sandhill crane in flight", "Antigone canadensis", Air, Ready, Own(|_| flies(&crane::SANDHILL))),
    is("crane-standing", "sandhill crane", "Antigone canadensis", Air, Ready, Own(|_| perches(&crane::SANDHILL))),
    is("duck", "mallard in flight", "Anas platyrhynchos", Air, Ready, Own(|_| flies(&duck::MALLARD))),
    is("duck-standing", "mallard", "Anas platyrhynchos", Air, Ready, Own(|_| perches(&duck::MALLARD))),
    is("goose", "greylag goose in flight", "Anser anser", Air, Ready, Own(|_| flies(&goose::GREYLAG))),
    is("goose-standing", "greylag goose", "Anser anser", Air, Ready, Own(|_| perches(&goose::GREYLAG))),
    is("turkey", "wild turkey in flight", "Meleagris gallopavo", Air, Ready, Own(|_| flies(&turkey::GOBBLER))),
    is("turkey-standing", "wild turkey", "Meleagris gallopavo", Air, Ready, Own(|_| perches(&turkey::GOBBLER))),
    is("roadrunner", "greater roadrunner in flight", "Geococcyx californianus", Land, Ready, Own(|_| flies(&roadrunner::ROADRUNNER))),
    is("roadrunner-standing", "greater roadrunner", "Geococcyx californianus", Land, Ready, Own(|_| perches(&roadrunner::ROADRUNNER))),
    is("hawk", "red-tailed hawk in flight", "Buteo jamaicensis", Air, Ready, Own(|_| flies(&hawk::RED_TAILED))),
    is("hawk-standing", "red-tailed hawk", "Buteo jamaicensis", Air, Ready, Own(|_| perches(&hawk::RED_TAILED))),
    is("turkey-vulture", "turkey vulture in flight", "Cathartes aura", Air, Ready, Own(|_| flies(&vulture::TURKEY))),
    is("white-backed-vulture", "white-backed vulture in flight", "Gyps africanus", Air, Ready, Own(|_| flies(&griffon::WHITE_BACKED))),
    is("rooster", "rooster", "Gallus gallus domesticus", Land, Ready, Own(|_| perches(&fowl::COCK))),
    is("hen", "hen", "Gallus gallus domesticus", Land, Ready, Own(|_| perches(&hen::HEN))),
    is("chick", "chick", "Gallus gallus domesticus", Land, Ready, Own(|_| perches(&chick::CHICK))),
    is("rooster-flying", "rooster in flight", "Gallus gallus domesticus", Land, Ready, Own(|_| flies(&fowl::COCK))),
    is("hummingbird", "ruby-throated hummingbird", "Archilochus colubris", Air, Ready, Own(|_| hummingbird_(hummingbird::Kind::Ruby))),
    is("annas-hummingbird", "Anna's hummingbird", "Calypte anna", Air, Ready, Own(|_| hummingbird_(hummingbird::Kind::Anna))),
    is("gull", "western gull in flight", "Larus occidentalis", Shore, Ready, Own(|_| flies(&gull::WESTERN))),
    is("gull-standing", "western gull", "Larus occidentalis", Shore, Ready, Own(|_| perches(&gull::WESTERN))),
    is("pelican", "brown pelican in flight", "Pelecanus occidentalis", Shore, Ready, Own(|_| flies(&pelican::CALIFORNIAN))),
    is("pelican-standing", "brown pelican", "Pelecanus occidentalis", Shore, Ready, Own(|_| perches(&pelican::CALIFORNIAN))),
    is("cormorant", "double-crested cormorant in flight", "Nannopterum auritum", Shore, Ready, Own(|_| flies(&cormorant::DOUBLE_CRESTED))),
    is("cormorant-standing", "double-crested cormorant", "Nannopterum auritum", Shore, Ready, Own(|_| perches(&cormorant::DOUBLE_CRESTED))),
    is("goldfinch", "American goldfinch in flight", "Spinus tristis", Air, Ready, Own(|_| flies(&goldfinch::MALE))),
    is("goldfinch-standing", "American goldfinch", "Spinus tristis", Air, Ready, Own(|_| perches(&goldfinch::MALE))),
    is("tern", "elegant tern in flight", "Thalasseus elegans", Shore, Ready, Own(|_| flies(&tern::ELEGANT))),
    is("frigatebird", "magnificent frigatebird in flight", "Fregata magnificens", Shore, Ready, Own(|_| flies(&frigatebird::MAGNIFICENT))),
    is("emperor-penguin", "emperor penguin", "Aptenodytes forsteri", Shore, Ready, Own(|_| penguin(&penguin::EMPEROR))),
    is("king-penguin", "king penguin", "Aptenodytes patagonicus", Shore, Ready, Own(|_| penguin(&penguin::KING))),
    is("african-penguin", "African penguin", "Spheniscus demersus", Shore, Ready, Own(|_| penguin(&penguin::AFRICAN))),
    is("seal", "harbour seal", "Phoca vitulina", Shore, Ready, Own(|_| seal_(seal::HARBOUR, &seal::SILVER))),
    is("elephant-seal-bull", "northern elephant seal, bull", "Mirounga angustirostris", Shore, Ready, Own(|_| seal_(elephant_seal::BULL, &elephant_seal::SCARRED))),
    is("elephant-seal-cow", "northern elephant seal, cow", "Mirounga angustirostris", Shore, Ready, Own(|_| seal_(elephant_seal::COW, &elephant_seal::FAWN))),
    is("elephant-seal-pup", "northern elephant seal, pup", "Mirounga angustirostris", Shore, Ready, Own(|_| seal_(elephant_seal::PUP, &elephant_seal::SLEEK))),
    is("sea-lion", "California sea lion", "Zalophus californianus", Shore, Ready, Own(|_| sea_lion_())),
    is("sea-otter", "sea otter", "Enhydra lutris", Shore, Ready, Own(otter)).furry(),
    is("blue-whale", "blue whale", "Balaenoptera musculus", Sea, Ready, swims!(whale::grow(false), |a, y, t| whale::swimmer(false, a, y, t))),
    is("blue-whale-calf", "blue whale, calf", "Balaenoptera musculus", Sea, Ready, swims!(whale::grow(true), |a, y, t| whale::swimmer(true, a, y, t))),
    is("humpback-whale", "humpback whale", "Megaptera novaeangliae", Sea, Ready, swims!(humpback::HUMPBACK.grow(false), |a, y, t| humpback::HUMPBACK.swimmer(false, a, y, t))),
    is("sperm-whale", "sperm whale", "Physeter macrocephalus", Sea, Ready, swims!(dolphin::SPERM_BULL.grow(), |a, y, t| dolphin::SPERM_BULL.swimmer(a, y, t))),
    is("orca", "orca, bull", "Orcinus orca", Sea, Ready, swims!(dolphin::ORCA_BULL.grow(), |a, y, t| dolphin::ORCA_BULL.swimmer(a, y, t))),
    is("orca-cow", "orca, cow", "Orcinus orca", Sea, Ready, swims!(dolphin::ORCA_COW.grow(), |a, y, t| dolphin::ORCA_COW.swimmer(a, y, t))),
    is("dolphin", "bottlenose dolphin", "Tursiops truncatus", Sea, Ready, swims!(dolphin::BOTTLENOSE.grow(), |a, y, t| dolphin::BOTTLENOSE.swimmer(a, y, t))),
    is("beluga", "beluga", "Delphinapterus leucas", Sea, Ready, swims!(dolphin::BELUGA.grow(), |a, y, t| dolphin::BELUGA.swimmer(a, y, t))),
    is("manatee", "Florida manatee", "Trichechus manatus", Sea, Ready, swims!(manatee_life::grow(), manatee_life::swimmer)),
    is("great-white", "great white shark", "Carcharodon carcharias", Sea, Ready, swims!(shark::GREAT_WHITE.grow(), |a, y, t| shark::GREAT_WHITE.swimmer(a, y, t))),
    is("megalodon", "megalodon", "Otodus megalodon", Sea, Ready, swims!(megalodon::MEGALODON.grow(), |a, y, t| megalodon::MEGALODON.swimmer(a, y, t))),
    is("hammerhead", "great hammerhead", "Sphyrna mokarran", Sea, Ready, swims!(hammerhead::GREAT_HAMMERHEAD.grow(), |a, y, t| { hammerhead::GREAT_HAMMERHEAD.swimmer(a, y, t) })),
    is("reef-shark", "grey reef shark", "Carcharhinus amblyrhynchos", Sea, Ready, swims!(reef_shark::GREY_REEF.grow(), |a, y, t| reef_shark::GREY_REEF.swimmer(a, y, t))),
    is("whale-shark", "whale shark", "Rhincodon typus", Sea, Ready, swims!(whale_shark::WHALE_SHARK.grow(), |a, y, t| whale_shark::WHALE_SHARK.swimmer(a, y, t))),
    is("goblin-shark", "goblin shark", "Mitsukurina owstoni", Sea, Ready, swims!(goblin_shark::GOBLIN.grow(), |a, y, t| goblin_shark::GOBLIN.swimmer(a, y, t))),
    is("leopard-shark", "leopard shark", "Triakis semifasciata", Sea, Ready, swims!(leopard::grow(), leopard::swimmer)),
    is("manta", "giant manta", "Mobula birostris", Sea, Ready, swims!(manta::MANTA.grow(), |a, y, t| manta::MANTA.swimmer(a, y, t))),
    is("bat-ray", "bat ray", "Myliobatis californica", Sea, Ready, swims!(batray::BAT_RAY.grow(), |a, y, t| batray::BAT_RAY.swimmer(a, y, t))),
    is("stingray", "southern stingray", "Hypanus americanus", Sea, Ready, swims!(stingray::STINGRAY.grow(), |a, y, t| stingray::STINGRAY.swimmer(a, y, t))),
    is("turtle", "green turtle", "Chelonia mydas", Sea, Ready, swims!(turtle::grow(), turtle::Rower::new)),
    is("salmon", "sockeye salmon", "Oncorhynchus nerka", Sea, Ready, swims!(salmon::grow(), salmon::swimmer)),
    is("moon-jelly", "moon jelly", "Aurelia aurita", Sea, Ready, Own(|_| jelly_())),
    fish!("trout", "rainbow trout", "Oncorhynchus mykiss"),
    fish!("koi", "koi", "Cyprinus rubrofuscus"),
    fish!("goldkoi", "golden koi", "Cyprinus rubrofuscus"),
    fish!("carp", "common carp", "Cyprinus carpio"),
    fish!("kingsalmon", "king salmon", "Oncorhynchus tshawytscha"),
    fish!("tuna", "yellowfin tuna", "Thunnus albacares"),
    fish!("marlin", "striped marlin", "Kajikia audax"),
    fish!("dorado", "dorado", "Coryphaena hippurus"),
    fish!("roosterfish", "roosterfish", "Nematistius pectoralis"),
    fish!("sardine", "Pacific sardine", "Sardinops sagax"),
    fish!("anchovy", "northern anchovy", "Engraulis mordax"),
    fish!("halibut", "California halibut", "Paralichthys californicus"),
    fish!("parrotfish", "bluebarred parrotfish", "Scarus ghobban"),
    fish!("kingangel", "king angelfish", "Holacanthus passer"),
    fish!("cortezangel", "Cortez angelfish", "Pomacanthus zonipectus"),
    fish!("barberfish", "barberfish", "Johnrandallia nigrirostris"),
    fish!("moorishidol", "Moorish idol", "Zanclus cornutus"),
    fish!("sergeant", "Panamic sergeant major", "Abudefduf troschelii"),
    fish!("bluetang", "blue tang", "Paracanthurus hepatus"),
    fish!("yellowtang", "yellow tang", "Zebrasoma flavescens"),
    fish!("cortezrainbow", "Cortez rainbow wrasse", "Thalassoma lucasanum"),
    fish!("kelpbass", "kelp bass", "Paralabrax clathratus"),
    fish!("lingcod", "lingcod", "Ophiodon elongatus"),
    fish!("leopardgrouper", "leopard grouper", "Mycteroperca rosacea"),
    fish!("bluerockfish", "blue rockfish", "Sebastes mystinus"),
    fish!("garibaldi", "garibaldi", "Hypsypops rubicundus"),
    fish!("rockfish", "vermilion rockfish", "Sebastes miniatus"),
    fish!("sheephead", "California sheephead", "Semicossyphus pulcher"),
    fish!("greenjack", "green jack", "Caranx caballus"),
    fish!("cabezon", "cabezon", "Scorpaenichthys marmoratus"),
    fish!("balloonfish", "balloonfish", "Diodon holocanthus"),
    fish!("sunfish", "ocean sunfish", "Mola mola"),
    fish!("piranha", "red piranha", "Pygocentrus nattereri"),
    fish!("moray", "green moray", "Gymnothorax castaneus"),
    fish!("wolfeel", "wolf eel", "Anarrhichthys ocellatus"),
    is("anglerfish", "humpback anglerfish", "Melanocetus johnsonii", Sea, Growing, swims!(bony::called("anglerfish") .expect("a fish") .grow(bony::Near::Close), |a, y, t| bony::called("anglerfish").expect("a fish").swimmer(a, y, t))),
    is("spinylobster", "California spiny lobster", "Panulirus interruptus", Sea, Ready, Own(|_| crawls("spinylobster"))),
    is("lobster", "American lobster", "Homarus americanus", Sea, Ready, Own(|_| crawls("lobster"))),
    is("dungeness", "Dungeness crab", "Metacarcinus magister", Sea, Ready, Own(|_| crawls("dungeness"))),
    is("sallylightfoot", "Sally Lightfoot crab", "Grapsus grapsus", Shore, Ready, Own(|_| crawls("sallylightfoot"))),
    is("sheepcrab", "sheep crab", "Loxorhynchus grandis", Sea, Ready, Own(|_| crawls("sheepcrab"))),
    is("spotprawn", "spot prawn", "Pandalus platyceros", Sea, Ready, Own(|_| crawls("spotprawn"))),
    is("hermitcrab", "blueband hermit crab", "Pagurus samuelis", Shore, Ready, Own(|_| crawls("hermitcrab"))),
    is("urchin", "purple urchin", "Strongylocentrotus purpuratus", Shore, Ready, Own(|_| creeps("urchin"))),
    is("ochrestar", "ochre star", "Pisaster ochraceus", Shore, Ready, Own(|_| creeps("ochrestar"))),
    is("batstar", "bat star", "Patiria miniata", Shore, Ready, Own(|_| creeps("batstar"))),
    is("sunflowerstar", "sunflower star", "Pycnopodia helianthoides", Shore, Ready, Own(|_| creeps("sunflowerstar"))),
    is("anemone", "giant green anemone", "Anthopleura xanthogrammica", Shore, Ready, Own(|_| creeps("anemone"))),
    is("spanishshawl", "Spanish shawl", "Flabellinopsis iodinea", Shore, Ready, Own(|_| creeps("spanishshawl"))),
    is("seaclown", "sea clown", "Triopha catalinae", Shore, Ready, Own(|_| creeps("seaclown"))),
    is("rattlesnake", "western diamondback", "Crotalus atrox", Small, Ready, Own(|_| snake_("rattlesnake"))),
    is("python", "Burmese python", "Python bivittatus", Small, Ready, Own(|_| snake_("python"))),
    is("cobra", "spectacled cobra", "Naja naja", Small, Ready, Own(|_| snake_("cobra"))),
    is("garter", "red-sided garter snake", "Thamnophis sirtalis", Small, Ready, Own(|_| snake_("garter"))),
    is("tarantula", "desert tarantula", "Aphonopelma chalcodes", Small, Ready, Own(|_| spider_("tarantula"))),
    is("jumping-spider", "bold jumping spider", "Phidippus audax", Small, Ready, Own(|_| spider_("jumping-spider"))),
    is("orb-weaver", "garden orb weaver", "Araneus diadematus", Small, Ready, Own(|_| spider_("orb-weaver"))),
    is("black-widow", "western black widow", "Latrodectus hesperus", Small, Ready, Own(|_| spider_("black-widow"))),
    is("stag-beetle", "stag beetle", "Lucanus cervus", Small, Ready, Own(|_| bug_("stag-beetle"))),
    is("wood-ant", "red wood ant", "Formica rufa", Small, Ready, Own(|_| bug_("wood-ant"))),
    is("firefly", "common eastern firefly", "Photinus pyralis", Small, Ready, Own(|_| bug_("firefly"))),
    is("luna-moth", "luna moth", "Actias luna", Small, Ready, Own(|_| bug_("luna-moth"))),
    is("water-strider", "pond skater", "Aquarius remigis", Small, Ready, Own(|_| bug_("water-strider"))),
    is("scorpion", "giant desert hairy scorpion", "Hadrurus arizonensis", Small, Ready, Own(|_| bug_("scorpion"))),
    is("monarch", "monarch", "Danaus plexippus", Small, Ready, Own(|_| butterfly_(butterfly::Kind::Monarch))),
    is("morpho", "blue morpho", "Morpho peleides", Small, Ready, Own(|_| butterfly_(butterfly::Kind::Morpho))),
    is("honey-bee", "honey bee", "Apis mellifera", Small, Ready, Own(|_| bee())),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_name_is_there_once() {
        for (i, e) in ALL.iter().enumerate() {
            assert!(
                std::ptr::eq(called(e.name).unwrap(), e),
                "{} twice, at {i}",
                e.name
            );
        }
        // Whoever adds a kind to one of these lists adds it here too.
        let lists = [
            bony::ALL.iter().map(|k| k.name).collect::<Vec<_>>(),
            decapod::ALL.iter().map(|k| k.name).collect(),
            snake::ALL.iter().map(|k| k.name).collect(),
            spider::ALL.iter().map(|k| k.name).collect(),
            primate::ALL.iter().map(|k| k.name).collect(),
        ];
        for name in lists.concat() {
            assert!(called(name).is_some(), "{name} is not in the catalogue");
        }
    }

    /// Where a movement begins again it goes on as smoothly as anywhere.
    #[test]
    fn movements_go_round() {
        for name in [
            "mouse",
            "orca",
            "garter",
            "king-penguin",
            "monarch",
            "tern",
            "dungeness",
        ] {
            let one = called(name).unwrap().grow(&Want {
                locks: Some(0),
                detail: 0.4,
                ..Want::default()
            });
            let long = one
                .body
                .vertices
                .iter()
                .map(|v| v.pos.length())
                .fold(0.0, f32::max);
            for clip in &one.clips {
                let (f, n) = (&clip.frames, clip.frames.len() - 1);
                for b in 0..f[0].len() {
                    let step = |i: usize| f[(i + 1) % n][b].1 - f[i % n][b].1;
                    let jump = |i: usize| (step(i + 1) - step(i)).length();
                    let most = (1..n - 2).map(jump).fold(0.0, f32::max);
                    let seam = [n - 2, n - 1, 0].map(jump).into_iter().fold(0.0, f32::max);
                    let much = (seam - most) / long;
                    assert!(much < 0.004, "{name} {} bone {b}: {much}", clip.name);
                }
            }
        }
    }
}
