//! The minds of townspeople and of wild animals: which facts speak for what.
//! All weights are here and nowhere else.

use super::life::Act;
use crate::brain::{Curve, FactId, Is, Mind, Task, TaskId, Watch};
use std::sync::{Arc, OnceLock};

macro_rules! table {
    ($(#[$note:meta])* $name:ident of $id:ident: $($field:ident),+ $(,)?) => {
        $(#[$note])*
        #[derive(Clone, Copy, Debug)]
        pub struct $name { $(pub $field: $id),+ }
    };
}

table! {
    /// What a person knows about themselves and the moment.
    Facts of FactId:
    hunger, tired, unwell, lonely, bored, drunk, low, poor, bedtime,
    diligent, honest, bold, social, hot,
    evening, dark, awake,
    // Of one offer.
    bare, broke, heard, temptation, habit, outdoors, liking, love,
    fear, urge, grime, craves,
}

table! {
    /// What a person can do.
    Tasks of TaskId:
    idle, sleep, eat, eat_out, stock_up, shop, soup, work, seek_work, ask, sell_car, buy_car, find_home,
    gather, picket, toilet, wash, cards, party, bar, visit, date, promise, mourn, study, make, park, square, fish, berries, game, steal, mug, burgle, heal, jail,
}

/// Fact and task handles, and the mind they belong to.
#[derive(Debug)]
pub struct Town {
    pub mind: Arc<Mind>,
    pub facts: Facts,
    pub tasks: Tasks,
}

const HOUR: f32 = 3600.0;

pub fn town() -> &'static Town {
    static TOWN: OnceLock<Town> = OnceLock::new();
    TOWN.get_or_init(|| {
        let mut m = Mind::new("person");
        let f = Facts {
            hunger: m.fact("hungry"),
            tired: m.scaled("tired", 0.0, 1.3),
            unwell: m.fact("unwell"),
            lonely: m.fact("lonely"),
            bored: m.fact("bored"),
            drunk: m.fact("drunk"),
            low: m.fact("low spirits"),
            poor: m.fact("poor"),
            bedtime: m.fact("bedtime"),
            diligent: m.fact("hard-working"),
            honest: m.fact("honest"),
            bold: m.fact("bold"),
            social: m.fact("sociable"),
            hot: m.fact("hot-headed"),
            evening: m.fact("free evening"),
            dark: m.fact("dark"),
            awake: m.fact("rested"),
            bare: m.fact("empty larder"),
            broke: m.fact("no money for food"),
            heard: m.fact("heard of a place"),
            temptation: m.fact("temptation"),
            habit: m.fact("habit"),
            outdoors: m.fact("outdoors"),
            liking: m.fact("liking for it"),
            love: m.fact("in love"),
            urge: m.fact("needs to go"),
            grime: m.fact("needs a wash"),
            fear: m.fact("afraid of the way"),
            craves: m.scaled("craving", -1.0, 1.0),
        };
        let line = || Curve::LINE;
        let hungry = || Curve::Press {
            middle: 0.52,
            steep: 11.0,
        };
        let longing = || Curve::Press {
            middle: 0.62,
            steep: 8.0,
        };
        // Half way up its scale is no craving at all; below it, somebody holds out.
        let craving = || Curve::Line {
            at0: -1.0,
            at1: 1.0,
        };
        // In shares of the scale of `tired`, which ends at 1.3.
        let worn = |x: f32| x / 1.3;
        let t = Tasks {
            idle: m.task(Task::new("idle").base(0.1).holds(0.0)),
            sleep: m.task(
                Task::new("sleep")
                    .pull(
                        1.15,
                        f.tired,
                        Curve::Press {
                            middle: worn(0.8),
                            steep: 13.0 * 1.3,
                        },
                    )
                    .pull(0.42, f.bedtime, line())
                    .to_the_end(),
            ),
            eat: m.task(Task::new("eat at home").pull(1.1, f.hunger, hungry())),
            eat_out: m.task(
                Task::new("eat out")
                    .weight(1.1)
                    .base(0.7)
                    .pull(0.25, f.bored, line())
                    .pull(0.1, f.social, line())
                    .pull(0.1, f.habit, line())
                    .pull(0.55, f.outdoors, line())
                    .gate(f.hunger, hungry())
                    .setback(HOUR),
            ),
            stock_up: m.task(
                Task::new("stock up")
                    .pull(0.34, f.bare, line())
                    .pull(0.06, f.habit, line())
                    .setback(HOUR),
            ),
            shop: m.task(
                Task::new("buy food")
                    .pull(1.067, f.hunger, hungry())
                    .setback(HOUR),
            ),
            // Pride keeps people away until they are really hungry.
            soup: m.task(
                Task::new("soup kitchen")
                    .pull(1.155, f.hunger, hungry())
                    .pull(-0.28, f.hunger, Curve::LESS)
                    .pull(-0.1, f.bold, line()),
            ),
            work: m.task(
                Task::new("work")
                    .base(0.72)
                    .pull(0.4, f.diligent, line())
                    .pull(0.15, f.poor, line())
                    .pull(-3.3 * 1.3, f.tired, Curve::Above(worn(0.86)))
                    .pull(
                        -0.6,
                        f.unwell,
                        Curve::Step {
                            at: 0.5,
                            low: 0.0,
                            high: 1.0,
                        },
                    )
                    .pull(-0.6, f.drunk, line())
                    .pull(-0.12, f.low, line())
                    .to_the_end(),
            ),
            seek_work: m.task(
                Task::new("look for work")
                    .base(0.22)
                    .pull(0.38, f.poor, line())
                    .pull(0.4, f.poor, line())
                    .times(f.diligent, line())
                    .pull(0.25, f.heard, line())
                    .pull(-0.06, f.low, line()),
            ),
            ask: m.task(
                Task::new("ask a friend")
                    .base(0.3)
                    .pull(0.3, f.social, line())
                    .pull(0.45, f.hunger, line())
                    .setback(6.0 * HOUR),
            ),
            sell_car: m.task(
                Task::new("sell the car")
                    .base(0.36)
                    .pull(0.3, f.hunger, line())
                    .setback(2.0 * HOUR),
            ),
            buy_car: m.task(Task::new("buy a car").base(0.42).setback(2.0 * HOUR)),
            find_home: m.task(Task::new("find a home").base(0.6)),
            bar: m.task(
                Task::new("go to the bar")
                    .pull(-0.4, f.fear, line())
                    .pull(0.6, f.lonely, longing())
                    .pull(0.45, f.bored, longing())
                    .pull(0.12, f.low, line())
                    .pull(0.12, f.habit, line())
                    .pull(0.7, f.craves, craving())
                    .gate(
                        f.social,
                        Curve::Line {
                            at0: 0.55,
                            at1: 1.15,
                        },
                    )
                    .gate(f.evening, line())
                    .gate(f.awake, line())
                    .weight(0.9)
                    .setback(HOUR)
                    .tiring(0.12, 0, 36.0 * HOUR),
            ),
            gather: m.task(
                Task::new("meet the others")
                    .base(0.42)
                    .pull(0.3, f.liking, line())
                    .pull(0.2, f.lonely, line())
                    .gate(f.low, Curve::Line { at0: 1.0, at1: 0.6 }),
            ),
            picket: m.task(Task::new("strike").base(0.62).pull(0.2, f.bold, line())),
            toilet: m.task(Task::new("go to the toilet").pull(
                1.3,
                f.urge,
                Curve::Press {
                    middle: 0.78,
                    steep: 16.0,
                },
            )),
            wash: m.task(Task::new("wash").pull(
                0.6,
                f.grime,
                Curve::Press {
                    middle: 0.55,
                    steep: 9.0,
                },
            )),
            cards: m.task(
                Task::new("play cards")
                    .pull(0.25, f.bored, longing())
                    .pull(0.7, f.craves, craving())
                    .pull(0.1, f.bold, line())
                    .gate(f.evening, line())
                    .gate(f.awake, line())
                    .weight(0.85)
                    .setback(HOUR)
                    .tiring(0.12, 0, 36.0 * HOUR),
            ),
            party: m.task(
                Task::new("go to a party")
                    .base(0.45)
                    .pull(0.35, f.social, line())
                    .pull(0.3, f.bored, line())
                    .pull(0.3, f.liking, line())
                    .gate(f.low, Curve::Line { at0: 1.0, at1: 0.5 }),
            ),
            visit: m.task(
                Task::new("visit a friend")
                    .pull(0.72, f.lonely, longing())
                    .pull(0.1, f.low, line())
                    .pull(0.08, f.habit, line())
                    .gate(f.evening, line())
                    .gate(f.awake, line())
                    .weight(0.85)
                    .setback(HOUR),
            ),
            date: m.task(
                Task::new("go out together")
                    .base(0.9)
                    .pull(0.4, f.love, line())
                    .pull(0.15, f.lonely, line())
                    .gate(f.drunk, Curve::Line { at0: 1.0, at1: 0.4 }),
            ),
            promise: m.task(
                Task::new("keep a promise")
                    .base(0.3)
                    .pull(0.4, f.honest, line())
                    .pull(0.3, f.liking, line())
                    .pull(0.1, f.lonely, line())
                    .gate(f.low, Curve::Line { at0: 1.0, at1: 0.6 })
                    .gate(f.drunk, Curve::Line { at0: 1.0, at1: 0.4 }),
            ),
            make: m.task(
                Task::new("work on their idea")
                    .base(0.12)
                    .pull(0.3, f.liking, line())
                    .pull(0.2, f.bored, line())
                    .pull(0.1, f.habit, line())
                    .gate(f.awake, line()),
            ),
            study: m.task(
                Task::new("go to class")
                    .base(0.5)
                    .pull(0.3, f.diligent, line()),
            ),
            mourn: m.task(Task::new("go to the funeral").base(0.95)),
            park: m.task(
                Task::new("go to the park")
                    .pull(-0.6, f.fear, line())
                    .pull(0.62, f.bored, longing())
                    .pull(0.2, f.lonely, longing())
                    .pull(0.1, f.habit, line())
                    .pull(0.3, f.outdoors, line())
                    .gate(f.awake, line())
                    .tiring(0.12, 0, 30.0 * HOUR),
            ),
            // GUESS: how strong, and how soon again.
            square: m.task(
                Task::new("sit out on the square")
                    .base(0.22)
                    .pull(-0.6, f.fear, line())
                    .pull(0.3, f.bored, line())
                    .pull(0.2, f.lonely, line())
                    .gate(f.outdoors, line())
                    .gate(f.awake, line())
                    .tiring(0.3, 0, 3.0 * HOUR),
            ),
            fish: m.task(
                Task::new("go fishing")
                    .pull(-0.6, f.fear, line())
                    .pull(0.8, f.bored, longing())
                    .pull(0.12, f.broke, line())
                    .pull(0.1, f.habit, line())
                    .gate(f.liking, line())
                    .gate(f.awake, line())
                    .weight(0.85)
                    .tiring(0.12, 0, 30.0 * HOUR),
            ),
            berries: m.task(
                Task::new("look for berries")
                    .pull(0.45, f.bored, longing())
                    .pull(0.4, f.broke, line())
                    .pull(0.2, f.bare, line())
                    .pull(0.1, f.habit, line())
                    .pull(-0.6, f.fear, line())
                    .gate(f.liking, line())
                    .gate(f.awake, line())
                    .weight(0.9)
                    .tiring(0.12, 0, 40.0 * HOUR),
            ),
            game: m.task(
                Task::new("go hunting")
                    .pull(0.55, f.bored, longing())
                    .pull(0.45, f.broke, line())
                    .pull(0.2, f.bare, line())
                    .pull(-0.4, f.fear, line())
                    .gate(f.liking, line())
                    .gate(f.awake, line())
                    .tiring(0.12, 0, 60.0 * HOUR),
            ),
            steal: m.task(
                Task::new("steal food")
                    .pull(0.95, f.temptation, line())
                    .pull(0.1, f.hunger, line())
                    .setback(6.0 * HOUR),
            ),
            mug: m.task(
                Task::new("rob somebody")
                    .pull(1.0, f.temptation, line())
                    .pull(0.12, f.bold, line())
                    .pull(0.1, f.hot, line())
                    .pull(0.06, f.low, line())
                    .gate(
                        f.dark,
                        Curve::Step {
                            at: 0.5,
                            low: 0.0,
                            high: 1.0,
                        },
                    )
                    .setback(12.0 * HOUR),
            ),
            burgle: m.task(
                Task::new("break in")
                    .base(0.05)
                    .pull(0.98, f.temptation, line())
                    .setback(12.0 * HOUR),
            ),
            heal: m.task(
                Task::new("get treated")
                    .base(0.35)
                    .pull(1.3, f.unwell, line())
                    .to_the_end(),
            ),
            jail: m.task(Task::new("sit in jail").base(9.0).to_the_end()),
        };
        m.watch(Watch {
            name: "needs food".into(),
            when: vec![(f.hunger, Is::AtLeast(GLANCE))],
            every: None,
            rethink: true,
        });
        Town {
            mind: Arc::new(m),
            facts: f,
            tasks: t,
        }
    })
}

/// A need this strong makes somebody look up from what they are doing.
pub const GLANCE: f32 = 0.8;

table! {
    WildFacts of FactId:
    hunger, thirst, tired, awake,
    // Of one place.
    fear, far, grass, lure, luck, skill, plenty,
}

table! {
    WildTasks of TaskId:
    rest, drink, graze, forage, carcass, hunt, mouse, catch, bins, hens, nose, bowl, roam,
}

#[derive(Debug)]
pub struct Wild {
    pub mind: Arc<Mind>,
    pub facts: WildFacts,
    pub tasks: WildTasks,
}

pub fn wild() -> &'static Wild {
    static WILD: OnceLock<Wild> = OnceLock::new();
    WILD.get_or_init(|| {
        let mut m = Mind::new("animal");
        let f = WildFacts {
            // Past 1 it starves, and past 1 it no longer cares about anything else.
            hunger: m.scaled("hungry", 0.0, 1.5),
            thirst: m.scaled("thirsty", 0.0, 1.5),
            tired: m.scaled("tired", 0.0, 1.3),
            awake: m.fact("its hours"),
            fear: m.fact("fear of the place"),
            far: m.scaled("far", 0.0, 5000.0),
            grass: m.fact("grass"),
            lure: m.fact("prey must come here"),
            luck: m.fact("whim"),
            skill: m.fact("skill at finding food"),
            plenty: m.fact("how much there is"),
        };
        let line = || Curve::LINE;
        let on = |x: f32| x / 1.5;
        let hungry = |x: f32| {
            Task::pull(
                Task::new(""),
                x,
                f.hunger,
                Curve::Rise {
                    from: on(0.15),
                    to: on(0.75),
                },
            )
            .times(f.awake, Curve::Line { at0: 0.4, at1: 1.0 })
            .pull(1.5 * x, f.hunger, Curve::Above(on(0.9)))
        };
        let named = |name: &str, mut t: Task| {
            t.name = name.into();
            t
        };
        let t = WildTasks {
            rest: m.task(
                Task::new("rest")
                    .base(0.24)
                    .pull(0.42, f.awake, Curve::LESS)
                    .pull(0.25 * 1.3, f.tired, line())
                    .holds(0.1),
            ),
            // Thirst in the end beats both the hour and the fear.
            drink: m.task(
                Task::new("drink")
                    .pull(
                        1.15,
                        f.thirst,
                        Curve::Rise {
                            from: on(0.22),
                            to: on(0.85),
                        },
                    )
                    .times(
                        f.awake,
                        Curve::Line {
                            at0: 0.55,
                            at1: 1.0,
                        },
                    )
                    .pull(1.15 * 1.5, f.thirst, Curve::Above(on(0.8)))
                    .pull(-0.5, f.fear, line())
                    .times(f.thirst, Curve::Drawn(vec![(0.0, 1.0), (on(1.0), 0.0)]))
                    .to_the_end(),
            ),
            graze: m.task(named(
                "graze",
                hungry(1.0)
                    .pull(-0.45, f.fear, line())
                    .pull(-0.3, f.far, line())
                    .pull(-0.35, f.grass, Curve::LESS)
                    .times(
                        f.hunger,
                        Curve::Rise {
                            from: on(0.15),
                            to: on(0.75),
                        },
                    ),
            )),
            forage: m.task(
                named("forage", hungry(0.72))
                    .gate(f.skill, line())
                    .pull(-0.3, f.far, line())
                    .pull(0.08, f.luck, line()),
            ),
            carcass: m.task(named("eat a carcass", hungry(0.95)).base(0.1).pull(
                -0.4,
                f.far,
                line(),
            )),
            hunt: m.task(
                named("hunt", hungry(0.88))
                    .pull(0.16, f.lure, line())
                    .times(f.hunger, line())
                    .pull(0.1, f.luck, line())
                    .pull(-0.2, f.far, line()),
            ),
            mouse: m.task(
                named("hunt mice", hungry(0.8))
                    .gate(f.plenty, line())
                    .pull(0.12, f.plenty, line())
                    .pull(-0.2, f.far, line())
                    .pull(0.08, f.luck, line()),
            ),
            catch: m.task(
                named("catch fish", hungry(0.85))
                    .gate(
                        f.plenty,
                        Curve::Rise {
                            from: 0.0,
                            to: 0.35,
                        },
                    )
                    .pull(0.35, f.plenty, line())
                    .pull(-0.3, f.fear, line())
                    .pull(-0.2, f.far, line()),
            ),
            bins: m.task(named("search the bins", hungry(1.05)).pull(-0.5, f.fear, line())),
            nose: m.task(
                named("follow a smell", hungry(0.95))
                    .pull(0.25, f.lure, line())
                    .pull(-0.5, f.fear, line())
                    .pull(-0.3, f.far, line()),
            ),
            bowl: m.task(named("eat at home", hungry(1.0)).pull(-0.1, f.far, line())),
            roam: m.task(
                Task::new("look around")
                    .base(0.2)
                    .pull(0.35, f.luck, line())
                    .pull(0.2, f.lure, line())
                    .pull(-0.4, f.fear, line())
                    .gate(
                        f.awake,
                        Curve::Line {
                            at0: 0.35,
                            at1: 1.0,
                        },
                    ),
            ),
            hens: m.task(
                named("take a hen", hungry(0.8))
                    .pull(0.4, f.luck, line())
                    .times(f.hunger, line())
                    .pull(-0.6, f.fear, line()),
            ),
        };
        Wild {
            mind: Arc::new(m),
            facts: f,
            tasks: t,
        }
    })
}

/// Acts that somebody breaks off when a need gets too strong. Animals do short
/// things only, and think after each.
pub fn can_glance(act: Act) -> bool {
    matches!(
        act,
        Act::Idle | Act::Park | Act::Fish | Act::Bar | Act::Visit(_)
    )
}
