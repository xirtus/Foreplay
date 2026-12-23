//! The live map in a browser: scripts/eris_page.sh builds it.

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    println!("This one is a browser page: scripts/eris_page.sh");
}

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(target_arch = "wasm32")]
mod live {
    use bevy_math::Vec2;
    use foreplay_eris::living::stuff::Spot;
    use foreplay_eris::living::{
        World, estate::Owner, land::PlaceKind, life::*, love::*, player::Do, street::Street,
        ways::Vice,
    };
    use std::fmt::Write;
    use wasm_bindgen::prelude::*;

    /// A string for JSON.
    fn q(s: &str) -> String {
        format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
    }

    fn list(items: impl Iterator<Item = String>) -> String {
        format!("[{}]", items.collect::<Vec<_>>().join(","))
    }

    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct Town {
        w: World,
    }

    #[wasm_bindgen]
    impl Town {
        #[wasm_bindgen(constructor)]
        pub fn new(seed: u32, homes: usize) -> Self {
            let mut w = World::county(u64::from(seed), 1, homes);
            // A day of a game lasts an hour, so walks and drives take a fitting part of it.
            w.rules.pace = 24.0;
            Self { w }
        }

        /// Lives on without anybody watching.
        pub fn skip(&mut self, seconds: u32) {
            self.w.watch(None);
            self.w.advance(seconds);
        }

        pub fn run(&mut self, seconds: f32, watch: bool) {
            self.w.watch(watch.then_some((Vec2::ZERO, 1.0e5)));
            self.w.frame(seconds);
        }

        pub fn now(&self) -> u32 {
            self.w.now
        }

        pub fn clock(&self) -> String {
            format!(
                "{}, {}",
                foreplay_eris::living::story::clock(self.w.now),
                self.w.season().name()
            )
        }

        pub fn dark(&self) -> f32 {
            dark(self.w.now)
        }

        pub fn land(&self) -> String {
            let l = &self.w.land;
            let roads = list(l.roads.iter().map(|r| {
                let (a, b) = (l.nodes[r.a as usize], l.nodes[r.b as usize]);
                format!("[{:.1},{:.1},{:.1},{:.1},{}]", a.x, a.y, b.x, b.y, r.limit)
            }));
            let places = list(l.places.iter().map(|p| {
                let r = l.roads[p.road as usize];
                let d = l.nodes[r.b as usize] - l.nodes[r.a as usize];
                format!(
                    "{{\"h\":{},\"f\":{},\"r\":{},\"n\":{},\"k\":\"{:?}\",\"x\":{:.1},\"y\":{:.1},\"a\":{:.3}}}",
                    p.house.map_or(-1, |h| h as i64),
                    p.floor,
                    p.road,
                    q(&p.name),
                    p.kind,
                    p.pos.x,
                    p.pos.y,
                    d.y.atan2(d.x)
                )
            }));
            let houses = list(l.houses.iter().map(|h| q(&h.name)));
            let lights = list(
                l.joins
                    .iter()
                    .enumerate()
                    .filter(|(_, j)| j.len() > 2)
                    .flat_map(|(n, j)| {
                        j.iter().map(move |&r| {
                            let at = l.nodes[n];
                            let d =
                                (l.nodes[l.far_end(r, n as u32) as usize] - at).normalize_or_zero();
                            let p = at + d * 7.0 + d.perp() * 4.6;
                            format!("[{r},{n},{:.1},{:.1}]", p.x, p.y)
                        })
                    }),
            );
            format!(
                "{{\"houses\":{houses},\"name\":{},\"roads\":{roads},\"places\":{places},\"lights\":{lights}}}",
                q(&l.towns[0].name)
            )
        }

        pub fn green(&self, road: u32, node: u32) -> bool {
            Street::green(&self.w.land, road, node, self.w.street.time)
        }

        /// Seven numbers each: id, kind, x, y, heading x and y, and what it is up to.
        /// Kinds: 0 a person, 1 a car, 2 and up the animals in the order of `Species::ALL`.
        pub fn beings(&self) -> Vec<f32> {
            let w = &self.w;
            let mut out = Vec::with_capacity(w.beings.len() * 7);
            for (i, b) in w.beings.iter().enumerate().filter(|(_, b)| b.alive) {
                let id = i as Id;
                let p = w.position(id);
                let mut h = Vec2::X;
                let mut kind = match b.soul {
                    Soul::Person(_) => 0.0,
                    Soul::Animal(s) => 2.0 + s as u8 as f32,
                };
                let mut act = b.act;
                if let Some(t) = &b.trip {
                    act = t.plan.act;
                    h = (t.to - t.from).normalize_or(Vec2::X);
                    if t.mode == Mode::Drive {
                        kind = 1.0;
                        if let Some(at) = w.street.place_of(id, &w.land) {
                            h = at.1;
                        }
                    }
                }
                let mood = match act {
                    Act::Work => 1.0,
                    Act::Patrol | Act::Answer(_) => 2.0,
                    Act::Steal | Act::Mug | Act::Burgle => 3.0,
                    Act::SeekWork | Act::Ask(_) | Act::Soup => 4.0,
                    Act::Sleep | Act::Rest => 5.0,
                    Act::Heal => 6.0,
                    Act::Jail => 7.0,
                    Act::Hunt => 8.0,
                    Act::Drink => 9.0,
                    _ => 0.0,
                };
                out.extend([id as f32, kind, p.x, p.y, h.x, h.y, mood]);
            }
            out
        }

        /// What lies on the ground, three numbers each: the material, and where.
        pub fn lying(&self) -> Vec<f32> {
            let l = &self.w.land;
            let mut out = Vec::new();
            for (spot, piles) in &self.w.lying {
                for (i, p) in piles.iter().enumerate().filter(|(_, p)| p.much > 15.0) {
                    let at = match *spot {
                        Spot::At(q) => {
                            let turn = p.stuff as u8 as f32 * 2.4 + i as f32;
                            l.places[q as usize].pos + Vec2::new(turn.cos(), turn.sin()) * 8.0
                        }
                        Spot::Road(r) => l.on_road(r, p.along),
                    };
                    out.extend([p.stuff as u8 as f32, at.x, at.y]);
                }
            }
            out
        }

        /// Streets where something happened to people lately, two numbers each: the
        /// road, and how bad it is.
        pub fn rough(&self) -> Vec<f32> {
            let streets = self.w.streets.iter().filter(|(_, s)| s.bad > 0.2);
            streets.flat_map(|(&r, s)| [r as f32, s.bad]).collect()
        }

        /// Couples who are close now, three numbers each: how, and where.
        /// 0 tender, 1 kissing, 2 dancing, 3 arguing, 4 asleep side by side.
        pub fn close(&self) -> Vec<f32> {
            let w = &self.w;
            w.couples()
                .into_iter()
                .filter_map(|(a, b)| {
                    let how = match w.closeness(a)?.0 {
                        Close::HoldHands | Close::Cuddle | Close::Comfort => 0.0,
                        Close::Kiss => 1.0,
                        Close::Dance => 2.0,
                        Close::Argue => 3.0,
                        Close::Asleep => 4.0,
                    };
                    let at = (w.position(a) + w.position(b)) * 0.5;
                    Some([how, at.x, at.y])
                })
                .flatten()
                .collect()
        }

        /// Somebody new in town whom the visitor plays.
        pub fn join(&mut self, name: &str) -> u32 {
            self.w.join(0, name, 27)
        }

        /// What the visitor's person can do now, in words. `null` for a journey.
        pub fn choices(&self) -> String {
            let w = &self.w;
            let away = w.player.is_none_or(|i| w.beings[i as usize].trip.is_some());
            if away && w.asked.is_none() {
                return "null".into();
            }
            list(w.choices().into_iter().map(|d| {
                // The people one could ask fill a list of their own.
                let kind = match d {
                    Do::Answer(_) => 0,
                    Do::Talk(_)
                    | Do::Ask(..)
                    | Do::BreakUp
                    | Do::Along(_)
                    | Do::Sorry(_)
                    | Do::Listen(_)
                    | Do::PayBack(_) => 2,
                    Do::Act(Act::Steal | Act::Mug | Act::Burgle, _) => 3,
                    _ => 1,
                };
                format!("[{kind},{}]", q(&w.choice_says(d)))
            }))
        }

        /// Does one of them, by its words: the list may have changed since.
        pub fn choose(&mut self, says: &str) -> bool {
            let all = self.w.choices();
            let d = all.into_iter().find(|&d| self.w.choice_says(d) == says);
            d.is_some_and(|d| self.w.choose(d))
        }

        pub fn go(&mut self, place: u32) -> bool {
            self.w.choose(Do::Go(place))
        }

        /// Where the visitor's person is, as a place, or -1 on the way.
        pub fn place(&self) -> i32 {
            let w = &self.w;
            w.player.map_or(-1, |i| {
                let b = &w.beings[i as usize];
                if b.trip.is_some() { -1 } else { b.at as i32 }
            })
        }

        /// A building: whose it is, what a week costs, and who lives or works there.
        pub fn building(&self, place: u32) -> String {
            let w = &self.w;
            let Some(e) = w.estate(place) else {
                return "null".into();
            };
            let home = w.kind(place) == PlaceKind::Home;
            let people = (0..w.beings.len() as Id)
                .filter(|&i| w.is_person(i) && w.beings[i as usize].alive)
                .filter(|&i| {
                    let p = w.who(i);
                    if home {
                        p.home == Some(place)
                    } else {
                        p.job.is_some_and(|j| w.jobs[j as usize].place == place)
                    }
                });
            let people = list(people.map(|i| format!("[{i},{}]", q(&w.beings[i as usize].name))));
            let owner = match e.owner {
                Owner::Person(i) => i as i64,
                _ => -1,
            };
            let idea = w.projects.iter().find(|x| x.place == place);
            let idea = idea.map_or("null".into(), |x| {
                let done = (x.done / x.takes * 100.0) as u32;
                let name = &w.beings[x.who as usize].name;
                let what = foreplay_eris::living::spaces::IDEAS[x.idea as usize];
                format!("[{},{},{},{done}]", x.who, q(name), q(what))
            });
            let till = w.firm(place).map_or(-1, |f| f.cash / 100);
            format!(
                "{{\"name\":{},\"home\":{home},\"owner\":[{owner},{}],\"rent\":{},\"rooms\":{},\"value\":{},\"loan\":{},\"owed\":{},\"till\":{till},\"idea\":{idea},\"guests\":{},\"people\":{people}}}",
                q(&w.land.places[place as usize].name),
                q(&w.owner_name(place)),
                e.rent / 100,
                e.rooms,
                e.value() / 100,
                e.loan / 100,
                e.owed,
                e.guests
            )
        }

        /// Where the cars stand that nobody drives now: place and colour number.
        pub fn parked(&self) -> Vec<u32> {
            let w = &self.w;
            w.beings
                .iter()
                .enumerate()
                .filter_map(|(i, b)| {
                    let Soul::Person(p) = b.soul else { return None };
                    let at = w.folk[p as usize].car?;
                    let away = b
                        .trip
                        .as_ref()
                        .is_some_and(|t| t.mode == Mode::Drive && b.at == at);
                    (b.alive && !away).then_some([at, i as u32])
                })
                .flatten()
                .collect()
        }

        /// For each place, whether somebody is awake there.
        pub fn lit(&self) -> Vec<u8> {
            let w = &self.w;
            w.land
                .places
                .iter()
                .map(|p| {
                    u8::from(
                        p.here
                            .iter()
                            .any(|&i| w.is_person(i) && w.beings[i as usize].act != Act::Sleep),
                    )
                })
                .collect()
        }

        /// Three numbers for each car: id, whether it brakes, whether it honks.
        pub fn cars(&self) -> Vec<f32> {
            self.w
                .street
                .cars
                .iter()
                .flat_map(|c| {
                    let k = c.controls();
                    [
                        c.id as f32,
                        u32::from(k.brake_lights) as f32,
                        u32::from(k.horn) as f32,
                    ]
                })
                .collect()
        }

        /// Stands the visitor in the road, or takes them away.
        pub fn stand(&mut self, x: f32, y: f32, there: bool) {
            self.w.street.player = there.then_some(Vec2::new(x, y));
        }

        pub fn events(&self) -> u32 {
            self.w.book.events.len() as u32
        }

        fn line(&self, i: u32) -> String {
            let e = &self.w.book.events[i as usize];
            let mut cast = format!("[{},{}]", e.who, q(&self.w.beings[e.who as usize].name));
            if let Some(o) = e.other {
                write!(cast, ",[{o},{}]", q(&self.w.beings[o as usize].name)).unwrap();
            }
            format!(
                "{{\"i\":{i},\"t\":{},\"s\":{},\"w\":{},\"k\":\"{:?}\",\"c\":{},\"who\":[{cast}]}}",
                q(&foreplay_eris::living::story::clock(e.when)),
                q(&self.w.say(i)),
                e.what.weight(),
                e.what,
                e.cause
            )
        }

        /// Everything told from event `from` on, that weighs at least `least`.
        pub fn log(&self, from: u32, least: f32) -> String {
            list(
                (from.max(1)..self.events())
                    .filter(|&i| self.w.book.events[i as usize].what.weight() >= least)
                    .map(|i| self.line(i)),
            )
        }

        /// An event and all that led to it.
        pub fn back(&self, event: u32) -> String {
            list(self.w.book.back(event).into_iter().map(|i| self.line(i)))
        }

        pub fn stories(&self, most: usize) -> String {
            list(
                self.w
                    .book
                    .stories(most)
                    .iter()
                    .map(|s| list(s.iter().map(|&i| self.line(i)))),
            )
        }

        pub fn who(&self, id: u32) -> String {
            let w = &self.w;
            let b = &w.beings[id as usize];
            let life = list(
                w.book
                    .of(id)
                    .filter(|&i| w.book.events[i as usize].what.weight() >= 0.5)
                    .map(|i| self.line(i)),
            );
            let mut s = format!(
                "{{\"id\":{id},\"name\":{},\"alive\":{},\"thinks\":{},\"hunger\":{:.2},\"thirst\":{:.2},\"tired\":{:.2},\"health\":{:.2},\"life\":{life}",
                q(&b.name),
                b.alive,
                q(&w.thinking(id)),
                b.hunger,
                b.thirst,
                b.tired,
                b.health
            );
            if w.is_person(id) {
                let p = w.who(id);
                let job = p.job.map_or("no job".to_string(), |j| {
                    let j = &w.jobs[j as usize];
                    format!(
                        "{} at {}",
                        j.trade.name(),
                        w.land.places[j.place as usize].name
                    )
                });
                let job = match () {
                    () if p.pension => "retired".into(),
                    () if p.student.is_some() => "studies at the college".into(),
                    () => job,
                };
                let home = p.home.map_or("no home".to_string(), |h| {
                    w.land.places[h as usize].name.clone()
                });
                let n = p.nature;
                let traits = [
                    (n.diligent, "hard-working", "easy-going"),
                    (n.hot, "hot-headed", "even-tempered"),
                    (n.kind, "kind", "cold"),
                    (n.honest, "honest", "crooked"),
                    (n.bold, "bold", "timid"),
                    (n.social, "chatty", "a loner"),
                ];
                let is = list(traits.iter().filter_map(|t| {
                    if t.0 > 0.64 {
                        Some(q(t.1))
                    } else if t.0 < 0.36 {
                        Some(q(t.2))
                    } else {
                        None
                    }
                }));
                let mut ties: Vec<&Tie> = p
                    .ties
                    .iter()
                    .filter(|t| t.friends || t.foes || t.owes > 0)
                    .collect();
                ties.sort_by(|a, b| b.like.abs().total_cmp(&a.like.abs()));
                let ties = list(ties.iter().take(8).map(|t| {
                    format!(
                        "[{},{},{:.2},{},{:.2}]",
                        t.who,
                        q(&w.beings[t.who as usize].name),
                        t.like,
                        t.owes / 100,
                        t.trust
                    )
                }));
                let love = p.heart.partner.map_or("null".into(), |o| {
                    let how = match () {
                        () if p.heart.married => "Married to",
                        () if p.home.is_some() && p.home == w.who(o).home => "Lives with",
                        () => "Going out with",
                    };
                    let name = &w.beings[o as usize].name;
                    format!("[{o},{},{},{}]", q(name), q(how), p.heart.cross)
                });
                let family = |k: &&Kid| {
                    !k.gone
                        && k.with
                            .is_some_and(|x| x == id || p.heart.partner == Some(x))
                };
                let kids = list(w.kids.iter().filter(family).map(|k| {
                    let first = k.name.split(' ').next().unwrap_or_default();
                    format!("[{},{}]", q(first), k.age(w.now))
                }));
                let owns = list(
                    w.owned_by(id)
                        .map(|h| format!("[{h},{}]", q(&w.land.places[h as usize].name))),
                );
                let mut has: Vec<String> = Vice::ALL
                    .iter()
                    .filter(|&&v| p.craving(v).known)
                    .map(|&v| match p.craving(v).quit {
                        0 => format!("Cannot stop {}", v.name()),
                        _ => format!("Swore to stop {}", v.name()),
                    })
                    .collect();
                has.extend(p.injuries.iter().map(|i| {
                    let how = if i.bad > i.stays {
                        "Hurt"
                    } else {
                        "Lasting injury"
                    };
                    format!("{how}: {}", i.part.name())
                }));
                let most = p.values.dearest();
                if p.values.of(most) > 0.3 {
                    has.push(format!("Cares most for {}", most.name()));
                }
                has.extend(w.circles_of(id).map(|(_, c)| match c.leader == Some(id) {
                    true => format!("Leads {}", c.name),
                    false => format!("Belongs to {}", c.name),
                }));
                if w.mayors.iter().flatten().any(|m| m.who == id) {
                    has.push("Mayor".into());
                }
                let has = list(has.iter().map(|x| q(x)));
                write!(s, ",\"dirty\":{:.2},\"has\":{has}", p.grime).unwrap();
                let marks = list(p.memories.marks.iter().map(|m| q(&w.say(m.event))));
                write!(s, ",\"stress\":{:.2},\"marks\":{marks}", p.strain.0).unwrap();
                write!(s, ",\"rent\":{},\"owns\":{owns}", w.rent_of(id) / 100).unwrap();
                write!(s, ",\"age\":{},\"money\":{},\"job\":{},\"home\":{},\"lonely\":{:.2},\"drunk\":{:.2},\"car\":{},\"love\":{},\"kids\":{},\"is\":{is},\"ties\":{ties}", p.age, p.money / 100, q(&job), q(&home), p.lonely, p.drunk, p.car.is_some() && !p.car_broken, love, kids).unwrap();
            } else if let Soul::Animal(k) = b.soul {
                write!(s, ",\"hours\":\"{:?}\"", k.nature().hours).unwrap();
            }
            s.push('}');
            s
        }

        /// People, looking for work, without a home, in jail, animals.
        pub fn count(&self) -> Vec<u32> {
            let w = &self.w;
            let mut n = vec![0; 6];
            n[5] = w.food_price(0) as u32;
            for b in w.beings.iter().filter(|b| b.alive) {
                if let Soul::Person(i) = b.soul {
                    let p = &w.folk[i as usize];
                    n[0] += 1;
                    n[1] += u32::from(p.job.is_none() && p.can_work());
                    n[2] += u32::from(p.home.is_none());
                    n[3] += u32::from(p.jailed_until > w.now);
                } else {
                    n[4] += 1;
                }
            }
            n
        }
    }
}
