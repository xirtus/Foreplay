//! The first life: beings born into an empty place, knowing one thing only,
//! that they are running down.
//!
//! Things lie around that look different. One look restores energy, one mends
//! the body, one hurts, one does nothing, and which is which is drawn anew for
//! every world. A being has to try them, remember, and find more before it runs
//! out. With more than one being, they also learn from watching each other.
//!
//! The deciding is [`crate::brain`], and the finding out is [`crate::drives`].

use crate::brain::{Brain, Choice, Curve, End, FactId, Mind, Task, TaskId};
use crate::drives::{Drives, Lore};
use crate::living::rng::Rng;
use bevy_math::Vec2;
use std::sync::{Arc, OnceLock};

pub const ENERGY: usize = 0;
pub const BODY: usize = 1;
/// How many looks a thing can have.
pub const LOOKS: usize = 5;
/// Half the size of the place, in metres.
pub const EDGE: f32 = 60.0;
const SIGHT: f32 = 18.0;
const SPEED: f32 = 2.2;
/// Remembered places that a being keeps in mind.
const PLACES: usize = 24;

#[derive(Clone, Copy, Debug)]
pub struct Thing {
    pub at: Vec2,
    pub look: u32,
    /// When it is there again. Before that it is used up.
    pub back: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub thing: u32,
    pub at: Vec2,
    pub look: u32,
    /// When it was last seen there.
    pub seen: f64,
    /// It was gone when last looked at.
    pub gone: bool,
}

/// What a being did that is worth telling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Moment {
    Born,
    /// Tried a look for the first time, and this is what it did.
    FoundOut {
        look: u32,
        change: [f32; 2],
    },
    /// Learned it from another one.
    Saw {
        look: u32,
        whom: u32,
    },
    Used {
        look: u32,
    },
    Died,
}

#[derive(Clone, Debug)]
pub struct Being {
    pub at: Vec2,
    pub drives: Drives<2>,
    pub lore: Lore<2>,
    pub places: Vec<Place>,
    pub brain: Brain,
    pub alive: bool,
    pub age: f64,
    /// Without it every moment is the first one: nothing is kept.
    pub remembers: bool,
    /// When it last looked at each part of the place.
    walked: Vec<f64>,
    goal: Option<Vec2>,
    think: f64,
}

#[derive(Clone, Copy, Debug)]
struct Ids {
    lack: FactId,
    relief: FactId,
    unknown: FactId,
    daring: FactId,
    near: FactId,
    take: TaskId,
    examine: TaskId,
    search: TaskId,
    rest: TaskId,
}

fn mind() -> &'static (Arc<Mind>, Ids) {
    static MIND: OnceLock<(Arc<Mind>, Ids)> = OnceLock::new();
    MIND.get_or_init(|| {
        let mut m = Mind::new("newborn");
        let lack = m.fact("running down");
        let relief = m.fact("relief it expects");
        let unknown = m.fact("never tried");
        let daring = m.fact("daring");
        let near = m.fact("near");
        let line = || Curve::LINE;
        let take = m.task(
            Task::new("go for what helps")
                .pull(1.6, relief, line())
                .pull(0.1, near, line())
                .gate(
                    relief,
                    Curve::Step {
                        at: 0.02,
                        low: 0.0,
                        high: 1.0,
                    },
                )
                .holds(0.05),
        );
        let examine = m.task(
            Task::new("try something unknown")
                .pull(0.7, daring, line())
                .pull(0.25, near, line())
                .gate(unknown, line())
                .holds(0.05),
        );
        let search = m.task(
            Task::new("search")
                .base(0.12)
                .pull(0.3, lack, line())
                .holds(0.0),
        );
        // Going about costs energy too, so with nothing pressing it saves it.
        let rest = m.task(
            Task::new("rest")
                .base(0.16)
                .pull(-0.3, lack, line())
                .holds(0.0),
        );
        (
            Arc::new(m),
            Ids {
                lack,
                relief,
                unknown,
                daring,
                near,
                take,
                examine,
                search,
                rest,
            },
        )
    })
}

#[derive(Clone, Debug)]
pub struct Cradle {
    pub now: f64,
    pub things: Vec<Thing>,
    pub beings: Vec<Being>,
    /// What each look really does. No being ever reads this.
    pub truth: [[f32; 2]; LOOKS],
    pub story: Vec<(f64, u32, Moment)>,
    rng: Rng,
}

const PARTS: usize = 8;
/// Targets that are no thing.
const SEARCH: u32 = u32::MAX;
const REST: u32 = u32::MAX - 1;

fn part(at: Vec2) -> usize {
    let i = |v: f32| (((v + EDGE) / (2.0 * EDGE) * PARTS as f32) as usize).min(PARTS - 1);
    i(at.y) * PARTS + i(at.x)
}

fn middle(p: usize) -> Vec2 {
    let i = |k: usize| (k as f32 + 0.5) / PARTS as f32 * 2.0 * EDGE - EDGE;
    Vec2::new(i(p % PARTS), i(p / PARTS))
}

impl Cradle {
    pub fn new(seed: u64, beings: usize) -> Self {
        let mut rng = Rng::new(seed);
        let mut truth = [
            [0.5, 0.0],
            [0.0, 0.45],
            [-0.05, -0.3],
            [0.0, 0.0],
            [-0.12, 0.0],
        ];
        for i in (1..LOOKS).rev() {
            truth.swap(i, rng.below(i + 1));
        }
        let mut spot = || Vec2::new(rng.range(-EDGE, EDGE), rng.range(-EDGE, EDGE)) * 0.95;
        let things = (0..45)
            .map(|i| Thing {
                at: spot(),
                look: (i % LOOKS) as u32,
                back: 0.0,
            })
            .collect();
        let (mind, _) = mind();
        let beings: Vec<Being> = (0..beings)
            .map(|i| Being {
                at: spot() * 0.3,
                drives: Drives::default(),
                lore: Lore::default(),
                places: Vec::new(),
                brain: Brain::new(Arc::clone(mind), i as u32),
                alive: true,
                age: 0.0,
                remembers: true,
                walked: vec![-1.0e4; PARTS * PARTS],
                goal: None,
                think: 0.0,
            })
            .collect();
        let story = (0..beings.len())
            .map(|i| (0.0, i as u32, Moment::Born))
            .collect();
        Self {
            now: 0.0,
            things,
            beings,
            truth,
            story,
            rng,
        }
    }

    pub fn step(&mut self, dt: f32) {
        self.now += f64::from(dt);
        for i in 0..self.beings.len() {
            if self.beings[i].alive {
                self.live(i, dt);
            }
        }
    }

    fn live(&mut self, i: usize, dt: f32) {
        let now = self.now;
        let b = &mut self.beings[i];
        b.age += f64::from(dt);
        let walks = b.goal.is_some();
        b.drives
            .live([if walks { 0.0085 } else { 0.0035 }, 0.0016], dt);
        if b.drives.level.iter().any(|&l| l <= 0.0) {
            b.alive = false;
            self.story.push((now, i as u32, Moment::Died));
            return;
        }
        b.walked[part(b.at)] = now;
        for (k, t) in self.things.iter().enumerate() {
            if t.at.distance_squared(b.at) < SIGHT * SIGHT {
                let gone = t.back > now;
                match b.places.iter_mut().find(|p| p.thing == k as u32) {
                    Some(p) => (p.at, p.look, p.seen, p.gone) = (t.at, t.look, now, gone),
                    None if !gone => b.places.push(Place {
                        thing: k as u32,
                        at: t.at,
                        look: t.look,
                        seen: now,
                        gone,
                    }),
                    None => {}
                }
            }
        }
        if b.remembers {
            if b.places.len() > PLACES {
                b.places.sort_by(|a, b| b.seen.total_cmp(&a.seen));
                b.places.truncate(PLACES);
            }
        } else {
            b.places.retain(|p| p.seen >= now);
            b.lore.known.clear();
            b.walked.fill(-1.0e4);
        }
        if now >= b.think {
            b.think = now + 0.5;
            self.think(i);
        }
        let b = &mut self.beings[i];
        let Some(goal) = b.goal else { return };
        let way = goal - b.at;
        b.at += way.clamp_length_max(SPEED * dt);
        if way.length() < 0.6 {
            b.goal = None;
            b.think = now;
            let done = *b.brain.doing().expect("walks for a reason");
            if done.target == SEARCH {
                b.brain.end(End::Done, f64::from(b.age as f32));
            } else {
                self.touch(i, done.target as usize);
            }
        }
    }

    /// Weighs all it knows of, and all it does not know yet.
    fn think(&mut self, i: usize) {
        let ids = mind().1;
        let now = self.now;
        let b = &mut self.beings[i];
        let time = f64::from(b.age as f32);
        b.brain.set(ids.lack, b.drives.pressure());
        b.brain.set(ids.daring, b.drives.daring());
        let mut offers = Vec::with_capacity(b.places.len());
        for p in &b.places {
            // What was used up may be back after a while.
            if p.gone && now - p.seen < 45.0 {
                continue;
            }
            let walk = p.at.distance(b.at) / SPEED;
            // Too far to get there alive.
            if walk > b.drives.left() * 0.95 {
                continue;
            }
            let near = (ids.near, 1.0 / (1.0 + walk / 8.0));
            match b.lore.of(p.look) {
                Some(known) => {
                    // An old sight is worth less than a new one.
                    let still = if p.gone {
                        0.4
                    } else {
                        1.0 - ((now - p.seen) / 600.0).min(0.5) as f32
                    };
                    let relief =
                        b.drives.relief(walk, known.change) * known.sure() * still - walk * 0.0015;
                    offers.push((ids.take, p.thing, [(ids.relief, relief), near]));
                }
                None => offers.push((ids.examine, p.thing, [(ids.unknown, 1.0), near])),
            }
        }
        // The part not looked at for longest, and not too far away.
        let worth = |k: usize| {
            ((now - b.walked[k]).min(400.0) / 400.0) as f32 - middle(k).distance(b.at) / 90.0
        };
        let next = (0..PARTS * PARTS)
            .filter(|&k| k != part(b.at))
            .max_by(|&a, &c| worth(a).total_cmp(&worth(c)))
            .unwrap_or(0);
        let mut look = b.brain.look(time);
        for (task, thing, with) in &offers {
            look.offer(*task, *thing, with);
        }
        look.offer(ids.search, SEARCH, &[]);
        look.offer(ids.rest, REST, &[]);
        if let Choice::Start(d) = look.choose() {
            b.goal = if d.target == REST {
                None
            } else if d.target == SEARCH {
                let off = Vec2::new(self.rng.range(-5.0, 5.0), self.rng.range(-5.0, 5.0));
                Some(middle(next) + off)
            } else {
                b.places.iter().find(|p| p.thing == d.target).map(|p| p.at)
            };
        }
    }

    fn touch(&mut self, i: usize, thing: usize) {
        let now = self.now;
        let t = self.things[thing];
        let time = f64::from(self.beings[i].age as f32);
        if t.back > now || t.at.distance(self.beings[i].at) > 1.0 {
            // Gone. It will remember that too.
            let b = &mut self.beings[i];
            b.brain.end(End::Failed, time);
            if let Some(p) = b.places.iter_mut().find(|p| p.thing == thing as u32) {
                (p.gone, p.seen) = (true, now);
            }
            return;
        }
        let does = self.truth[t.look as usize];
        let b = &mut self.beings[i];
        b.drives.change(does);
        // A full being notices what was left over as well.
        let felt = does;
        let known = b.lore.of(t.look);
        let first = known.is_none();
        b.lore.learn(t.look, felt, 1.0);
        b.brain.end(End::Done, time);
        self.story.push((
            now,
            i as u32,
            if first {
                Moment::FoundOut {
                    look: t.look,
                    change: felt,
                }
            } else {
                Moment::Used { look: t.look }
            },
        ));
        // Used up. Another one of its kind comes up somewhere else.
        let back = now + f64::from(self.rng.range(25.0, 60.0));
        let at = Vec2::new(self.rng.range(-EDGE, EDGE), self.rng.range(-EDGE, EDGE)) * 0.95;
        self.things[thing].back = back;
        if self.rng.chance(0.5) {
            self.things[thing].at = at;
        }
        // Whoever stands by sees what it did to this one.
        let here = self.beings[i].at;
        for o in (0..self.beings.len()).filter(|&o| o != i) {
            let w = &mut self.beings[o];
            if w.alive && w.remembers && w.at.distance(here) < SIGHT {
                let news = w.lore.of(t.look).is_none();
                w.lore.learn(t.look, felt, 0.4);
                if news {
                    self.story.push((
                        now,
                        o as u32,
                        Moment::Saw {
                            look: t.look,
                            whom: i as u32,
                        },
                    ));
                }
            }
        }
    }
}
