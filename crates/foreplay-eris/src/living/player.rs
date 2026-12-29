//! The player as one more person in the world.
//!
//! Same purse, same landlord, same bosses, same police, same hearts. The only
//! difference is who decides: nobody asks this person's brain, the game does.
//! [`World::choices`] lists what is possible where the player stands, and
//! [`World::choose`] does it. Whatever others want of the player waits in
//! [`World::asked`] for an answer.

use crate::living::circles::Value;
use crate::living::estate::Owner;
use crate::living::land::{PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::mind::CAR;
use crate::living::story::What;
use crate::living::world::{Purse, World};

/// Something to do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Do {
    Go(PlaceId),
    /// Anything people do, for this long.
    Act(Act, Time),
    Talk(Id),
    Ask(Id, Wish),
    BreakUp,
    /// Ask a friend to come along for a few hours, or say goodbye to them.
    Along(Id),
    PartWays,
    /// Become one of a circle (see `World::circles`), or leave it.
    Join(u32),
    Leave(u32),
    /// Vote for this one, or stand for mayor oneself, for something.
    Vote(Id),
    Run(Value),
    /// Ask everybody you like to your home tomorrow evening.
    Invite,
    /// Say sorry to somebody.
    Sorry(Id),
    /// Listen to somebody who has a hard time.
    Listen(Id),
    /// Hand over what is owed.
    PayBack(Id),
    Buy(PlaceId),
    OpenShop(PlaceId),
    /// Rent a studio, for an idea.
    Studio(PlaceId),
    Quit,
    /// To whoever is waiting for an answer.
    Answer(bool),
    /// A word in passing. See [`crate::living::encounter`] for these and what comes of them.
    Greet(Id),
    Insult(Id),
    Calm(Id),
    Threaten(Id),
    /// Takes the gun out, or puts it away.
    Gun(bool),
    /// Makes whoever serves here open the till.
    HoldUp(PlaceId),
    /// Drives off in this person's car.
    TakeCar(Id),
    /// Puts the hands up for the officer who said stop.
    GiveUp,
}

/// What one of two can ask the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wish {
    GoOut,
    /// A time and a place to meet.
    Date,
    MoveIn,
    Marry,
    Child,
}

/// Somebody waits for the player's answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Asked {
    pub by: Id,
    pub wish: Wish,
    pub at: Time,
}

/// How long somebody waits before they take silence for a no.
const WAITS: Time = 2 * DAY;

impl World {
    /// A new person in town, moved by the player. Grown up, with a little
    /// money and no home, like anybody who steps off the bus.
    pub fn join(&mut self, town: u16, name: &str, age: u32) -> Id {
        let id = self.person(town, None);
        self.beings[id as usize].name = name.into();
        let p = self.who_mut(id);
        (p.age, p.pension, p.car) = (age.max(18), false, None);
        let more = 60_000 - p.money;
        if more > 0 {
            self.pay(Purse::Outside, Purse::Person(id), more);
        }
        let at = self.beings[id as usize].at;
        let e = self.note(What::CameToTown, id, None, Some(at), 0, 0);
        self.beings[id as usize].threads = Threads {
            money: e,
            work: e,
            home: e,
            ..Threads::default()
        };
        self.player = Some(id);
        self.start(id, Act::Idle, DAY);
        id
    }

    /// The player's id, if one has joined this world.
    pub fn player_id(&self) -> Option<Id> {
        self.player
    }

    pub(crate) fn is_player(&self, id: Id) -> bool {
        self.player == Some(id)
    }

    /// Somebody wants to know something of the player.
    pub(crate) fn ask_player(&mut self, by: Id, wish: Wish) {
        if self.asked.is_none() {
            self.asked = Some(Asked {
                by,
                wish,
                at: self.now,
            });
        }
    }

    pub(crate) fn player_hour(&mut self) {
        self.police_forget();
        self.somebody_tips_off();
        if self.asked.is_some_and(|a| a.at + WAITS < self.now) {
            self.answer(false);
        }
    }

    /// When a game moves the player's body itself: they have walked in here.
    pub fn player_enters(&mut self, place: PlaceId) {
        let Some(id) = self.player else { return };
        if self.beings[id as usize].at == place && self.beings[id as usize].trip.is_none() {
            return;
        }
        self.feel(id);
        self.settle_work(id);
        if self.beings[id as usize].trip.take().is_some() {
            self.off_the_road(id);
        }
        self.runs_from_police(id, place);
        let old = self.beings[id as usize].at as usize;
        self.land.places[old].here.retain(|&o| o != id);
        self.beings[id as usize].at = place;
        self.land.places[place as usize].here.push(id);
        self.start(id, Act::Idle, DAY);
        self.brings_along(place);
        self.turns_up_again(id, place);
    }

    /// All the player could do now, where they are.
    pub fn choices(&self) -> Vec<Do> {
        let mut out = Vec::new();
        let Some(id) = self.player else { return out };
        let b = &self.beings[id as usize];
        if self.asked.is_some() {
            out.extend([Do::Answer(true), Do::Answer(false)]);
        }
        let p = self.who(id);
        if !b.alive || b.trip.is_some() || p.jailed_until > self.now {
            return out;
        }
        let (at, now, town) = (b.at, self.now, b.town);
        let kind = self.kind(at);
        let mine = p.home == Some(at);
        let mut add = |if_: bool, act: Act, lasts: Time| {
            if if_ {
                out.push(Do::Act(act, lasts));
            }
        };
        let others: Vec<Id> = self.land.places[at as usize]
            .here
            .iter()
            .copied()
            .filter(|&o| o != id && self.is_person(o) && self.beings[o as usize].alive)
            .collect();
        let awake = |o: &Id| !matches!(self.beings[*o as usize].act, Act::Sleep | Act::Heal);
        let open = self.open(at) && self.will_not_serve(id, at).is_none();
        let firm = self.firm(at);
        let job = p.job.map(|j| &self.jobs[j as usize]);

        if let Some(d) = p.heart.date.filter(|d| d.place == at && !d.came) {
            add(now + HOUR > d.at, Act::Date(d.with), 2 * HOUR);
        }
        if let Some((v, _)) = self.expected(id).filter(|e| e.1 == at) {
            add(true, Act::Meet(v.to), 90 * MINUTE);
        }
        if let Some(f) = self.funerals.iter().find(|f| f.place == at) {
            add(now + HOUR > f.at, Act::Mourn(f.who), HOUR);
        }
        if let Some((i, _, _)) = self.gathering(id).filter(|g| g.1.place == at) {
            add(true, Act::Circle(i), 2 * HOUR);
        }
        if let Some(x) = self.party_for(id).filter(|x| x.place == at) {
            add(true, Act::Party(x.host), 3 * HOUR);
        }
        add(mine && p.larder > 0, Act::Eat, 30 * MINUTE);
        let bath = mine || kind == PlaceKind::Chapel;
        add(bath && p.grime > 0.3, Act::Wash, 25 * MINUTE);
        let indoors = kind != PlaceKind::Park && !kind.wild();
        add(indoors && p.urge > 0.4, Act::Toilet, 4 * MINUTE);
        let night = Do::Act(Act::Sleep, 8 * HOUR);
        let bed = mine || kind == PlaceKind::Chapel && self.sleepers(Some(at)) < 12;
        add(bed && b.tired > 0.3, Act::Sleep, 8 * HOUR);
        if let Some(j) = job.filter(|j| j.place == at) {
            let (from, to) = j.shift(now);
            let act = if j.trade == Trade::Officer {
                Act::Patrol
            } else {
                Act::Work
            };
            add(from <= now + HOUR, act, to.saturating_sub(now));
        }
        add(
            job.is_none() && firm.is_some() && p.can_work(),
            Act::SeekWork,
            25 * MINUTE,
        );
        match kind {
            PlaceKind::Diner => add(
                open && p.money >= self.meal_price(town),
                Act::EatOut,
                40 * MINUTE,
            ),
            PlaceKind::Grocery => {
                add(
                    open && p.money >= self.food_price(town),
                    Act::Shop,
                    25 * MINUTE,
                );
                add(open, Act::Steal, 12 * MINUTE);
            }
            PlaceKind::Bar => {
                add(open && p.money >= 800, Act::Bar, 2 * HOUR);
                add(open && p.money >= 2_000, Act::Cards, 2 * HOUR);
            }
            PlaceKind::Woods | PlaceKind::Meadow => {
                let berries = self.land.places[at as usize].small.berries;
                add(berries > 0.15, Act::Forage, 2 * HOUR);
                add(true, Act::Hunt, 150 * MINUTE);
            }
            PlaceKind::Park => add(true, Act::Park, HOUR),
            PlaceKind::Waterhole => add(true, Act::Fish, 150 * MINUTE),
            PlaceKind::Clinic => add(b.health < 0.8, Act::Heal, 9 * HOUR),
            PlaceKind::Chapel => add(b.hunger > 0.4, Act::Soup, 30 * MINUTE),
            PlaceKind::Garage => {
                add(
                    open && p.car.is_none() && p.money >= CAR,
                    Act::BuyCar,
                    40 * MINUTE,
                );
                add(open && p.car.is_some(), Act::SellCar, 40 * MINUTE);
            }
            PlaceKind::Home if !mine => {
                let e = self.estate(at);
                add(
                    p.home.is_none()
                        && e.is_some_and(|e| {
                            p.money >= e.rent && self.lives(at) < e.rooms as usize
                        }),
                    Act::FindHome,
                    30 * MINUTE,
                );
                add(others.is_empty(), Act::Burgle, 20 * MINUTE);
            }
            _ => {}
        }
        add((1..=5).contains(&others.len()), Act::Mug, 5 * MINUTE);
        add(true, Act::Idle, HOUR);
        if self.project(id).is_some_and(|x| x.place == at) {
            out.push(Do::Act(Act::Make, 3 * HOUR));
        }
        let rent = self.estate(at).map_or(0, |e| e.rent);
        if kind == PlaceKind::Studio
            && !self.is_let(at)
            && self.project(id).is_none()
            && p.money >= rent
        {
            out.push(Do::Studio(at));
        }
        if job.is_some() {
            out.push(Do::Quit);
        }
        if self.price(id, at).is_some() {
            out.push(Do::Buy(at));
        }
        if firm.is_some_and(|f| !f.public && f.boss.is_none()) && p.money >= 320_000 {
            out.push(Do::OpenShop(at));
        }
        let mut street = Vec::new();
        if self.told_to_stop().is_some() {
            street.push(Do::GiveUp);
        }
        for &o in others.iter().filter(|o| self.may_speak_to(**o)).take(8) {
            street.extend([Do::Greet(o), Do::Insult(o), Do::Threaten(o)]);
            if self.is_cross(o) {
                street.push(Do::Calm(o));
            }
        }
        street.push(Do::Gun(!self.guise().gun));
        if self.at_the_till(id, at).is_some() {
            street.push(Do::HoldUp(at));
        }
        street.extend(self.cars_here(id, at).into_iter().take(4).map(Do::TakeCar));
        for o in others.into_iter().filter(awake).take(8) {
            let met = p.tie(o).map_or(0, |t| t.met);
            if met == 0 || met + HOUR <= now {
                out.push(Do::Talk(o));
            }
            if self.along.is_none() && p.likes(o) > 0.0 && p.tie(o).is_some() {
                out.push(Do::Along(o));
            }
            if self.owes_sorry(id, o) {
                out.push(Do::Sorry(o));
            }
            if p.tie(o).is_some_and(|t| t.owes > 0 && p.money >= t.owes) {
                out.push(Do::PayBack(o));
            }
            let q = self.who(o);
            if q.strain.0 > 0.5 && (q.eased == 0 || q.eased + 3 * DAY < now) {
                out.push(Do::Listen(o));
            }
            if p.heart.partner.is_none() && self.may_love(id, o) {
                out.push(Do::Ask(o, Wish::GoOut));
            }
        }
        if let Some(o) = p
            .heart
            .partner
            .filter(|&o| self.beings[o as usize].at == at)
        {
            let with = |w| Do::Ask(o, w);
            let one_roof = self.live_together(id, o);
            if p.heart.date.is_none() {
                out.push(with(Wish::Date));
            }
            if !one_roof {
                out.push(with(Wish::MoveIn));
            }
            if !p.heart.married {
                out.push(with(Wish::Marry));
            }
            if one_roof && p.heart.due == 0 {
                out.push(with(Wish::Child));
            }
            out.push(Do::BreakUp);
        }
        out.extend(self.open_circles(id, at).into_iter().map(Do::Join));
        out.extend(p.circles.iter().map(|&c| Do::Leave(c)));
        if let Some(r) = self.races.get(town as usize).and_then(|r| r.as_ref()) {
            let others = r.runners.iter().filter(|x| Some(x.who) != r.mine);
            out.extend(others.map(|x| Do::Vote(x.who)));
            let known = p.ties.iter().filter(|t| t.friends).count() >= 3;
            if known && p.record == 0 && !r.runners.iter().any(|x| x.who == id) {
                out.extend(Value::ALL.map(Do::Run));
            }
        }
        if self.along.is_some() {
            out.push(Do::PartWays);
        }
        let had = p.hosted > 0 && p.hosted + 4 * DAY > now;
        if mine && !had && p.money > 10_000 && self.would_ask(id).len() > 1 {
            out.push(Do::Invite);
        }
        out.extend(street);
        // Tired people see their bed first.
        if b.tired > 0.8
            && let Some(i) = out.iter().position(|d| *d == night)
        {
            out.swap(0, i);
        }
        out
    }

    /// Does it. False when it could not be done, and nothing has changed then.
    pub fn choose(&mut self, what: Do) -> bool {
        let Some(id) = self.player else { return false };
        if let Do::Go(place) = what {
            let b = &self.beings[id as usize];
            let ok = b.alive && b.trip.is_none() && self.who(id).jailed_until <= self.now;
            if ok && b.at != place {
                self.runs_from_police(id, place);
                self.player_plan(id, Act::Idle, place, DAY);
                self.brings_along(place);
            }
            return ok;
        }
        if !self.choices().contains(&what) {
            return false;
        }
        let at = self.beings[id as usize].at;
        match what {
            Do::Go(_) => {}
            Do::Act(act, lasts) => self.player_plan(id, act, at, lasts),
            Do::Talk(o) => self.meet(id, o, at),
            Do::Ask(o, wish) => self.player_asks(id, o, wish, at),
            Do::BreakUp => {
                if let Some(o) = self.partner(id) {
                    let guest = self.who(id).heart.guest || !self.live_together(id, o);
                    let (goes, stays) = if guest { (id, o) } else { (o, id) };
                    let why = self.beings[id as usize].threads.love;
                    self.part(goes, stays, at, 9, why);
                }
            }
            Do::Join(c) => self.join_circle(id, c, None, at),
            Do::Leave(c) => self.leave_circle(id, c),
            Do::Vote(o) => {
                let town = self.beings[id as usize].town as usize;
                if let Some(r) = &mut self.races[town] {
                    r.mine = Some(o);
                }
            }
            Do::Run(v) => self.player_runs(id, v),
            Do::Along(o) => self.ask_along(id, o, at),
            Do::PartWays => self.part_ways(),
            Do::Invite => {
                let guests = self.would_ask(id);
                self.invite(id, at, guests, 0);
            }
            Do::Sorry(o) => self.say_sorry(id, o, at),
            Do::Listen(o) => {
                let why = self.beings[o as usize].threads.body;
                self.comfort(id, o, at, why);
            }
            Do::PayBack(o) => {
                let (owed, why) = self.who(id).tie(o).map_or((0, 0), |t| (t.owes, t.because));
                let paid = self.pay(Purse::Person(id), Purse::Person(o), owed);
                self.note(What::PaidBack, id, Some(o), Some(at), why, paid);
                self.paid_back(id, o);
            }
            Do::Buy(place) => return self.purchase(id, place),
            Do::OpenShop(place) => {
                let f = self.firm_at(place);
                self.open_shop(f, id);
            }
            Do::Studio(place) => return self.take_studio(id, place),
            Do::Quit => {
                let why = self.beings[id as usize].threads.work;
                self.lose_job(id, What::Quit, why, 0);
            }
            Do::Answer(yes) => self.answer(yes),
            Do::Greet(o) => self.greets(id, o),
            Do::Insult(o) => self.insults(id, o),
            Do::Calm(o) => self.calms(id, o),
            Do::Threaten(o) => self.threatens(id, o),
            Do::Gun(out) => self.shows_gun(id, out),
            Do::HoldUp(place) => self.holds_up(id, place),
            Do::TakeCar(o) => self.takes_car(id, o),
            Do::GiveUp => self.gives_up(id),
        }
        true
    }

    fn player_plan(&mut self, id: Id, act: Act, place: PlaceId, lasts: Time) {
        self.interrupt(
            id,
            Plan {
                act,
                place,
                lasts: lasts.max(MINUTE),
                why: Vec::new(),
            },
        );
    }

    fn player_asks(&mut self, id: Id, o: Id, wish: Wish, here: PlaceId) {
        if wish == Wish::GoOut {
            self.ask_out(id, o, here);
            return;
        }
        let h = self.who(o).heart;
        let love = self.beings[id as usize].threads.love;
        let yes = !h.cross
            && match wish {
                Wish::GoOut | Wish::Date => true,
                Wish::MoveIn => h.bond > 0.5,
                Wish::Marry => h.bond > 0.68,
                Wish::Child => h.bond > 0.6 && self.may_have_child(id, o),
            };
        if yes {
            self.grant(id, o, wish, here);
        } else {
            let e = self.note(What::NotYet, o, Some(id), Some(here), love, wish as i64);
            self.beings[id as usize].threads.love = e;
        }
    }

    /// Both want it, so it happens.
    pub(crate) fn grant(&mut self, a: Id, b: Id, wish: Wish, here: PlaceId) {
        let love = self.beings[a as usize].threads.love;
        match wish {
            Wish::GoOut => self.go_out(a, b, here, love),
            Wish::Date => self.say_when(a, b),
            Wish::MoveIn => self.move_in(a, b, love),
            Wish::Marry => self.marry(a, b, here, love),
            Wish::Child => self.expect_child(a, b, here, love),
        }
    }

    fn answer(&mut self, yes: bool) {
        let (Some(id), Some(q)) = (self.player, self.asked.take()) else {
            return;
        };
        if !self.beings[q.by as usize].alive || !self.beings[id as usize].alive {
            return;
        }
        let here = self.beings[id as usize].at;
        let still = q.wish == Wish::GoOut || self.partner(id) == Some(q.by);
        if yes && still {
            self.grant(q.by, id, q.wish, here);
        } else if q.wish == Wish::GoOut {
            self.turned_down(q.by, id, here);
        } else if still {
            self.closer(id, q.by, -0.06);
            let love = self.beings[q.by as usize].threads.love;
            let e = self.note(What::NotYet, id, Some(q.by), None, love, q.wish as i64);
            self.beings[q.by as usize].threads.love = e;
        }
    }

    /// The down payment, if the place is for sale and `id` has the money.
    pub fn price(&self, id: Id, place: PlaceId) -> Option<i64> {
        let e = self.estate(place)?;
        let down = e.value() / 20;
        let sells = !matches!(e.owner, Owner::Person(_));
        (sells && self.who(id).money >= down).then_some(down)
    }

    /// A choice in words.
    pub fn choice_says(&self, what: Do) -> String {
        let name = |i: Id| self.beings[i as usize].name.clone();
        let ask = |by: String, w: Wish| match w {
            Wish::GoOut => format!("{by} to go out"),
            Wish::Date => format!("{by} out for the evening"),
            Wish::MoveIn => format!("{by} to move in together"),
            Wish::Marry => format!("{by} to marry"),
            Wish::Child => format!("{by} to have a child"),
        };
        let town = self.player.map_or(0, |i| self.beings[i as usize].town);
        let here = self.player.map_or(0, |i| self.beings[i as usize].at);
        let rent = self.estate(here).map_or(0, |e| e.rent / 100);
        match what {
            Do::Go(p) => format!("Go to {}", self.land.places[p as usize].name),
            Do::Talk(o) => format!("Talk to {}", name(o)),
            Do::Ask(o, w) => format!("Ask {}", ask(name(o), w)),
            Do::BreakUp => "Break up".into(),
            Do::Join(c) => format!("Join {}", self.circles[c as usize].name),
            Do::Leave(c) => format!("Leave {}", self.circles[c as usize].name),
            Do::Vote(o) => format!("Vote for {}", name(o)),
            Do::Run(v) => format!("Stand for mayor, for {}", v.name()),
            Do::Along(o) => format!("Ask {} to come along", name(o)),
            Do::PartWays => "Say goodbye to your company".into(),
            Do::Invite => "Ask your friends to a party tomorrow".into(),
            Do::Sorry(o) => format!("Say sorry to {}", name(o)),
            Do::Listen(o) => format!("Sit down with {} and listen", name(o)),
            Do::PayBack(o) => format!("Pay {} back", name(o)),
            Do::Buy(p) => {
                let e = self.estate(p).map_or(0, |e| e.value() / 100);
                format!(
                    "Buy it for ${e} (${} now, the bank lends the rest)",
                    (e + 19) / 20
                )
            }
            Do::OpenShop(_) => "Open it again with your savings".into(),
            Do::Studio(_) => format!("Rent the studio (${rent} a week)"),
            Do::Quit => "Quit the job".into(),
            Do::Greet(o) => format!("Greet {}", name(o)),
            Do::Insult(o) => format!("Insult {}", name(o)),
            Do::Calm(o) => format!("Calm {} down", name(o)),
            Do::Threaten(o) => format!("Threaten {}", name(o)),
            Do::Gun(true) => "Take out your gun".into(),
            Do::Gun(false) => "Put your gun away".into(),
            Do::HoldUp(_) => "Hold up the till".into(),
            Do::TakeCar(o) => format!("Take {}'s car", name(o)),
            Do::GiveUp => "Put your hands up".into(),
            Do::Answer(yes) => {
                let Some(q) = self.asked else {
                    return String::new();
                };
                let wants = match q.wish {
                    Wish::GoOut => "go out with",
                    Wish::Date => "spend the evening with",
                    Wish::MoveIn => "move in with",
                    Wish::Marry => "marry",
                    Wish::Child => "have a child with",
                };
                let word = if yes { "Yes" } else { "No" };
                format!("{word}, to {}, who wants to {wants} you", name(q.by))
            }
            Do::Act(act, _) => match act {
                Act::Idle => "Wait an hour".into(),
                Act::Sleep => "Sleep".into(),
                Act::Eat => "Eat at home".into(),
                Act::EatOut => format!("Eat (${})", self.meal_price(town) / 100),
                Act::Shop => format!("Buy food (${} a meal)", self.food_price(town) / 100),
                Act::Steal => "Steal food".into(),
                Act::Work | Act::Patrol => "Work the shift".into(),
                Act::SeekWork => "Ask for work".into(),
                Act::Soup => "Have the soup".into(),
                Act::Bar => "Have a few drinks".into(),
                Act::Date(o) => format!("Spend the evening with {}", name(o)),
                Act::Circle(i) => format!("Join in with {}", self.circles[i as usize].name),
                Act::Wash => "Wash".into(),
                Act::Toilet => "Use the bathroom".into(),
                Act::Cards => "Play cards for money".into(),
                Act::Party(o) if Some(o) == self.player => "Open the door to your guests".into(),
                Act::Party(o) => format!("Join the party of {}", name(o)),
                Act::Meet(o) => format!("Wait for {}, as promised", name(o)),
                Act::Mourn(o) => format!("Say goodbye to {}", name(o)),
                Act::Park => "Sit in the sun".into(),
                Act::Fish => "Fish".into(),
                Act::Forage => "Look for berries and mushrooms".into(),
                Act::Hunt => "Hunt deer".into(),
                Act::Mug => "Rob somebody".into(),
                Act::Burgle => "Break in".into(),
                Act::BuyCar => format!("Buy a car (${})", CAR / 100),
                Act::SellCar => "Sell the car".into(),
                Act::FindHome => format!("Take a room (${rent} a week)"),
                Act::Make => "Work on your idea".into(),
                Act::Heal => "See the nurse".into(),
                _ => format!("{act:?}"),
            },
        }
    }
}
