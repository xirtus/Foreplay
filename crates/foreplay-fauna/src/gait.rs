//! How an animal stands, walks, trots, gallops, looks about and grazes.
//!
//! Speed and size choose the gait, as they do for real animals: the Froude
//! number says when a walk stops paying. A foot on the ground stays where it
//! is, and the leg above it bends to reach it. In the air it swings to where
//! the body will need it next.

use crate::muzzle::Grin;
use crate::plan::{Gait, Leg, Plan, bone, dice};
use crate::toes::{FLAT, Toes};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use foreplay_motion::animal::graze::{Grazer, Grazes};
use foreplay_motion::animal::land::Way;
use foreplay_motion::animal::pounce;
use foreplay_motion::animal::rest::{Lies, Rest};
use foreplay_motion::animal::sit::{Sit, Wash};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::{Arc, OnceLock};

mod curls;
mod eyes;
mod faces;
mod hunt;
pub use hunt::{Part, Pull, Trunk};
pub(crate) use hunt::WIDE;
mod sits;
mod solid;
mod stretches;

pub use eyes::{Blinker, Glance, Sleep};

/// What the head is doing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Head {
    /// Carried low and easy, the way it walks when nothing is wrong.
    Easy,
    /// High, ears forward: something moved.
    Up,
    /// Lips to the ground, to drink or to smell.
    Ground,
    /// Cropping grass, bite after bite. See [`Walker::moves_on`].
    Graze,
    /// Turned towards a point in the world.
    Look(Vec3),
    /// Muzzle to the sky, howling again and again. For wolves, coyotes and dogs.
    Howl,
}

/// What the animal wants to do now. Eris, or a player, decides this.
#[derive(Clone, Copy, Debug)]
pub struct Intent {
    /// Metres a second.
    pub speed: f32,
    /// Radians a second, left is positive.
    pub turn: f32,
    pub head: Head,
    /// 0 calm, 1 alarmed: ears, tail and stiffness show it.
    pub alarm: f32,
    /// 0 upright, 1 creeping: belly near the ground, head low and level, steps
    /// even in time. Also while it stands and waits.
    pub low: f32,
}

impl Intent {
    pub const STAND: Self = Self {
        speed: 0.0,
        turn: 0.0,
        head: Head::Easy,
        alarm: 0.0,
        low: 0.0,
    };

    pub fn go(speed: f32) -> Self {
        Self {
            speed,
            ..Self::STAND
        }
    }

    pub fn head(self, head: Head) -> Self {
        Self { head, ..self }
    }

    pub fn low(self, low: f32) -> Self {
        Self { low, ..self }
    }
}

#[derive(Clone, Copy, Debug)]
struct Foot {
    /// Where the tip of the hoof is.
    toe: Vec3,
    /// Where it left the ground.
    from: Vec3,
    /// 0..1 through the air, or none while it stands.
    air: Option<f32>,
    /// How much sooner than its stride has it, as a share of the stride: as
    /// it sets off, a foot already stands under the body.
    sooner: f32,
    /// How far down its leg last asked the body to come.
    asks: f32,
    /// How far the hoof is rolled over its tip.
    roll: f32,
    /// How it holds its toes, if they move, and how firmly they stand.
    toes: Toes,
    flat: f32,
    free: f32,
    /// How hard its leg pushes, and how hard it swings.
    hold: f32,
    swing: f32,
    /// How far through its swing the leg gives in, 0..1.
    loose: f32,
    /// Where it was seen last, and how fast it went.
    seen: (Vec3, Vec3),
    /// What is left of a leap or a walk in what comes after it.
    late: Late,
    /// How far it keeps out of what lies there, and how fast that changes: see
    /// [`Walker::beside`].
    aside: [Vec3; 2],
}

/// How much of its first stance a standing animal leaves out as it sets off.
const SOONER: f32 = 0.25;
/// Part of a swing in which the body lets go of a foot, or gets ready for it.
const LETS: f32 = 0.3;

/// How the plane of an arm turns to reach `to` from its top, wherever that is:
/// as from `ahead` by the shortest way, so that it only turns over right
/// behind the shoulder. `part` of that, the rest as `side` has it. The
/// foot is `wide` out in that plane.
fn ahead_of(ahead: Vec3, to: Vec3, wide: f32, side: Quat, part: f32) -> Quat {
    let mut turn = side;
    let mut goal = to;
    for _ in 0..3 {
        let way = goal.normalize_or(ahead);
        let near = side.slerp(Quat::from_rotation_arc(ahead, way), part);
        let (x, z) = (near * Vec3::X, near * Vec3::Z);
        let out = (x - way * way.dot(x)).normalize_or(x);
        let on = (z - out * out.dot(z)).normalize_or(z);
        turn = Quat::from_mat3(&bevy_math::Mat3::from_cols(out, on.cross(out), on));
        goal = to - out * wide;
    }
    turn
}

/// How far a foot still is from where its stride has it, and how fast that shrinks:
/// a leap ends anywhere in a stride, and a walk may stop there. The feet find into it like something with weight.
#[derive(Clone, Copy, Debug, Default)]
struct Late {
    off: [Vec3; 2],
    loose: [f32; 2],
    /// Where it was and how fast it went, and then the length of a step, until the walk's own speed is known.
    was: Option<(Vec3, Vec3, Option<f32>)>,
}

impl Foot {
    /// Where the tip of the hoof is seen.
    fn shown(&self) -> Vec3 {
        self.toe + self.late.off[0] + self.aside[0]
    }
}

/// Where the animal can be held, and the solid parts other animals avoid.
/// These are in bone space. Their world positions still follow each pose.
#[derive(Debug)]
struct Contacts {
    spots: hunt::Spots,
    bulk: Vec<(usize, solid::Ball)>,
}

impl Contacts {
    fn measure(plan: &Plan) -> Self {
        Self { spots: hunt::spots(plan), bulk: solid::bulk(plan) }
    }
}

#[derive(Debug)]
struct SharedPlan {
    plan: Plan,
    contacts: OnceLock<Contacts>,
}

/// An immutable body plan for a herd. Walkers share the measurements of its
/// flesh, never the motion of their feet, expression, rest or stride. The
/// first close contact measures the body. Walking alone needs no such scan.
#[derive(Clone, Debug)]
pub struct WalkerTemplate(Arc<SharedPlan>);

impl WalkerTemplate {
    #[must_use]
    pub fn new(plan: Plan) -> Self {
        Self(Arc::new(SharedPlan { plan, contacts: OnceLock::new() }))
    }

    /// The same plan can grow the animal's visible body and coat.
    #[must_use]
    pub fn plan(&self) -> &Plan {
        &self.0.plan
    }

    /// An independent walker at this position and heading.
    #[must_use]
    pub fn spawn(&self, at: Vec3, yaw: f32) -> Walker {
        Walker::start(self.plan(), at, yaw, ContactSource::Shared(self.clone()))
    }
}

#[derive(Clone, Debug)]
enum ContactSource {
    Ready(Arc<Contacts>),
    Shared(WalkerTemplate),
}

impl ContactSource {
    fn get(&self) -> &Contacts {
        match self {
            Self::Ready(contacts) => contacts,
            Self::Shared(template) => template.0.contacts.get_or_init(|| Contacts::measure(template.plan())),
        }
    }
}

/// One moving animal.
#[derive(Clone, Debug)]
pub struct Walker {
    plan: Plan,
    /// How long its strides are and how its body leads.
    way: Option<Way>,
    /// The ground under the middle of the animal.
    pub at: Vec3,
    pub yaw: f32,
    pub speed: f32,
    /// 0..1 through the stride.
    pub phase: f32,
    /// Which of [`Plan::gaits`], and between two while it changes.
    pub gait: f32,
    feet: [Foot; 4],
    /// Last planted world position of each forepaw (L/R) for direct-register hind placement.
    prev_front_toe: [Option<Vec3>; 2],
    /// Bends of neck, nape and head, then the turn, each with its speed.
    neck: [(f32, f32); 4],
    pitch: f32,
    drop: f32,
    lean: f32,
    /// How far the trunk is bent into its turn, and how fast it speeds up.
    /// Both have weight: the last number is where each is on its way to.
    curl: [f32; 2],
    push: [f32; 2],
    /// How far the shoulders are let down to reach the ground.
    bow: f32,
    /// How high the lips were after the last step, while the head is down.
    lips: f32,
    alarm: f32,
    /// Whether it wants to lie, how far it is down, and how high its breastbone
    /// is when it stands.
    rests: bool,
    rest: Rest,
    lies: &'static Lies,
    grazes: &'static Grazes,
    grazer: Grazer,
    /// Whether it wants to sit, and how far it does.
    sits: bool,
    sit: Sit,
    seat: Option<sits::Seat>,
    /// How far its hind feet are told to come up under it.
    comes: f32,
    /// Whether it washes its face, and how far it is with it.
    washes: bool,
    wash: Wash,
    /// Whether it curls up as it lies, and how far it has, with its speed.
    curls: bool,
    ring: (f32, f32),
    stretch: stretches::Stretch,
    eyes: eyes::Eyes,
    /// How far its back tips and sinks and its rump tucks under for that.
    bed: [f32; 3],
    /// Seconds into its howling.
    howl: f32,
    /// Whether its folded feet were set out ahead for getting up.
    set: bool,
    keel: f32,
    /// How low it creeps, eased, and the leap it is in.
    creep: f32,
    /// How evenly its feet come down for it. That changes no faster than it steps.
    even: f32,
    /// Whether it was walking in the last step.
    walks: bool,
    leap: Option<Leap>,
    /// How long one that hops sits before the next hop.
    waits: f32,
    /// How far a frog's long ankles have swung back in line with its legs, 0 to 1.
    trails: f32,
    /// How far its toes have followed them, once they are off the ground.
    limp: f32,
    /// How far its legs go by their joints and not by their feet, in the air.
    flung: f32,
    /// How high it is off its legs' usual height, with its speed: up in a leap,
    /// down as it lands.
    dip: (f32, f32),
    /// Nose down by this much, and the back bent by that, in a leap. Each with
    /// where it is on its way to.
    tilt: [f32; 2],
    coil: [f32; 2],
    /// How much its strides are stilled.
    hush: f32,
    /// Bones of a heavy tail, and how low the middle of each may come.
    tail: Vec<(usize, f32)>,
    /// How high the ground is behind it, from under its middle on, every 0.6 leg lengths.
    behind: [f32; 5],
    /// The ground all round one that lies: from where, and how high at every half leg length.
    round: Option<(Vec2, [f32; 64])>,
    /// How much that rises, in radians, where its back lies.
    lay: f32,
    /// And how much it rises there to its left.
    across: f32,
    /// What it holds, how it was hit, and where others can hold it.
    grip: Option<hunt::Grip>,
    fall: Option<hunt::Fall>,
    contacts: ContactSource,
    /// Another animal's body to keep out of, with the time since it was told so.
    near: Option<(hunt::Trunk, f32)>,
    /// How far its head is tipped to one side, to cut with the teeth of a cheek.
    cocked: f32,
    /// How much its tail swings to keep its balance.
    steers: f32,
    /// How far a foot stays behind where it should be by now, in hip heights.
    lags: f32,
    /// How much it has to do with another one, and how far each foot came along.
    bound: f32,
    along: [f32; 4],
    /// How far its jaws are open, in radians, how fast they open, and how far it was
    /// told to.
    gape: [f32; 3],
    /// How its lips are drawn.
    grin: Grin,
    /// What it feels, once it was told.
    face: Option<faces::Face>,
    /// Prey that it drags along.
    load: Option<hunt::Load>,
    /// Where long hair blows, with its speed.
    stream: (Vec3, Vec3),
    time: f32,
}

/// An animal in the middle of a movement.
#[derive(Clone, Debug)]
pub struct Pose {
    /// Every bone: its turn, and where it starts.
    pub joints: Vec<(Quat, Vec3)>,
    /// How far the end of a loose lock is blown from where it would hang.
    pub stream: Vec3,
    /// How hard the muscles work.
    pub effort: Effort,
}

/// How hard an animal works, 0 slack to 1 all it has.
#[derive(Clone, Copy, Debug, Default)]
pub struct Effort {
    /// The muscles that carry it and push it on, by leg.
    pub hold: [f32; 4],
    /// The muscles that bring the leg forward, by leg.
    pub swing: [f32; 4],
    pub back: f32,
    pub neck: f32,
}

fn ease(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

fn toward(x: f32, to: f32, rate: f32, dt: f32) -> f32 {
    to + (x - to) * (-rate * dt).exp()
}

/// A spring that never swings past `to`. A long step is taken in short ones: in one
/// piece it would swing wider each time, in a small animal already at 60 steps a second.
fn settles<T>(x: &mut T, v: &mut T, to: T, w: f32, dt: f32)
where
    T: Copy + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<f32, Output = T>,
{
    let parts = (w * dt / 0.3).ceil().clamp(1.0, 64.0);
    let dt = dt / parts;
    for _ in 0..parts as usize {
        *v = *v + ((to - *x) * (w * w) - *v * (2.0 * w)) * dt;
        *x = *x + *v * dt;
    }
}

fn flat(yaw: f32, x: f32, z: f32) -> Vec2 {
    let (s, c) = yaw.sin_cos();
    vec2(c * x + s * z, c * z - s * x)
}

type Joint = (Quat, Vec3);

/// How high the body still is when the forefeet touch, in hip heights.
const LANDS: f32 = 0.10;

/// A leap that was begun.
#[derive(Clone, Copy, Debug)]
struct Leap {
    /// Where the forefeet land.
    to: Vec3,
    time: f32,
    /// How long it gathers itself, and the speed it has then.
    gathers: f32,
    speed: f32,
    flight: Option<Flown>,
    /// Where its feet were a moment ago.
    last: Option<[Vec3; 4]>,
    /// Feet off the ground: where they are from the body, and their speed.
    free: [(Vec3, Vec3); 4],
    /// Where the hind feet push off.
    plants: [Option<Vec3>; 4],
    /// Which of them have left the ground.
    gone: [bool; 4],
}

/// The part of it that is settled once it pushes off.
#[derive(Clone, Copy, Debug)]
struct Flown {
    air: pounce::Flight,
    push: f32,
    way: Vec3,
    from: Vec3,
    speed: f32,
    turn: f32,
    /// From the forefeet to all four.
    lands: f32,
}

impl Leap {
    fn ends(&self) -> f32 {
        self.gathers + self.flight.map_or(1.0, |f| f.push + f.air.time + f.lands)
    }
}

/// How high the top of a leg stands.
fn hip_high(plan: &Plan, i: usize) -> f32 {
    plan.bones[plan.legs[i].upper].head.y
}

impl Walker {
    /// Measure all close-contact geometry now. For several copies of a plan,
    /// use [`WalkerTemplate`] to share those measurements on demand.
    pub fn new(plan: &Plan, at: Vec3, yaw: f32) -> Self {
        Self::start(plan, at, yaw, ContactSource::Ready(Arc::new(Contacts::measure(plan))))
    }

    fn start(plan: &Plan, at: Vec3, yaw: f32, contacts: ContactSource) -> Self {
        let feet = [0, 1, 2, 3].map(|i| {
            let toe = plan.bones[plan.legs[i].foot].tail;
            let p = flat(yaw, toe.x, toe.z);
            let toe = at + vec3(p.x, 0.0, p.y);
            Foot {
                toe,
                from: toe,
                air: None,
                sooner: 0.0,
                asks: 0.0,
                roll: 0.0,
                toes: Toes::default(),
                flat: 1.0,
                free: 0.0,
                hold: 0.2,
                swing: 0.0,
                loose: 0.0,
                seen: (toe, Vec3::ZERO),
                late: Late::default(),
                aside: [Vec3::ZERO; 2],
            }
        });
        let keel = plan
            .flesh
            .iter()
            .filter(|f| f.bone == bone::CHEST)
            .map(|f| (f.a.y - f.ra).min(f.b.y - f.rb))
            .fold(0.7 * plan.hip, f32::min);
        let mut tail = crate::croc_body::drags(plan);
        tail.extend(crate::herp::drags(plan));
        let lies = crate::ways::lies(plan.name);
        let grazes = crate::ways::grazes(plan.name);
        let seat = sits::seat(plan);
        let whole = plan;
        let mut plan = plan.clone();
        plan.flesh.clear();
        plan.antlers.clear();
        let mut it = Self {
            way: crate::ways::of(plan.name),
            plan,
            at,
            yaw,
            speed: 0.0,
            phase: dice(1, yaw.to_bits() as u64),
            gait: 0.0,
            feet,
            prev_front_toe: [None; 2],
            neck: [(0.2, 0.0), (0.1, 0.0), (-0.2, 0.0), (0.0, 0.0)],
            pitch: 0.0,
            drop: 0.0,
            lean: 0.0,
            curl: [0.0; 2],
            push: [0.0; 2],
            bow: 0.0,
            lips: f32::NAN,
            alarm: 0.0,
            rests: false,
            rest: Rest::default(),
            lies,
            grazes,
            grazer: Grazer::new(yaw.to_bits() ^ at.x.to_bits() ^ 0x5bd1_e995),
            sits: false,
            sit: Sit::default(),
            seat,
            comes: 0.0,
            washes: false,
            wash: Wash::default(),
            curls: false,
            ring: (0.0, 0.0),
            stretch: stretches::Stretch::default(),
            eyes: eyes::Eyes::default(),
            bed: [0.0; 3],
            howl: 0.0,
            set: false,
            keel,
            creep: 0.0,
            even: 0.0,
            walks: false,
            leap: None,
            waits: 0.0,
            trails: 0.0,
            limp: 0.0,
            flung: 0.0,
            dip: (0.0, 0.0),
            tilt: [0.0; 2],
            coil: [0.0; 2],
            hush: 0.0,
            tail,
            grip: None,
            fall: None,
            contacts,
            near: None,
            behind: [0.0; 5],
            round: None,
            lay: 0.0,
            across: 0.0,
            cocked: 0.0,
            steers: 0.0,
            lags: 0.0,
            bound: 0.0,
            along: [0.0; 4],
            gape: [0.0; 3],
            grin: Grin::default(),
            face: None,
            load: None,
            stream: (Vec3::ZERO, Vec3::ZERO),
            time: 0.0,
        };
        it.bed = it.beds(whole);
        it
    }

    /// A value between the gait it leaves and the one it takes.
    fn between(&self, of: impl Fn(&Gait) -> f32) -> f32 {
        let g = &self.plan.gaits;
        let i = (self.gait as usize).min(g.len() - 2);
        of(&g[i]) + (of(&g[i + 1]) - of(&g[i])) * (self.gait - i as f32)
    }

    /// Speed as its legs feel it: 1 is what a fall from its hips would give.
    fn pace(&self) -> f32 {
        self.speed / (9.81 * self.plan.hip).sqrt()
    }

    /// Length of one stride at this speed.
    pub fn stride(&self) -> f32 {
        let h = self.plan.hip;
        if let Some(way) = &self.way {
            return h * way.stride(self.pace());
        }
        let froude = self.speed * self.speed / (9.81 * h);
        (2.4 * h * froude.powf(0.34)).max(0.55 * h) * self.between(|g| g.stride)
    }

    /// How far a start tips its nose up, in radians; a stop tips it down.
    fn tips(&self) -> f32 {
        self.way.map_or(0.0, |w| w.squats) * self.push[0]
    }

    /// How far a body with this much weight bends into a turn, in radians.
    fn bent(&self, turn: f32) -> f32 {
        let h = self.plan.hip;
        let bent = 1.2 * h * turn / self.speed.hypot(0.5 * (9.81 * h).sqrt());
        self.way.map_or(0.0, |w| w.bends) * bent.tanh()
    }

    /// Let it lie down, or get up again. It gets up by itself before it goes
    /// anywhere, and stands still until it is up.
    pub fn rest(&mut self, rests: bool) {
        self.rests = rests;
    }

    /// 0 on its feet, 1 lying on its breastbone with its legs under it.
    pub fn down(&self) -> f32 {
        self.rest.down()
    }

    /// Put it down where it has been lying for a while.
    pub fn settle(&mut self) {
        self.rests = true;
        self.rest = Rest::settled();
    }

    /// Leap so that the forefeet land at `to`, from a crouch, a walk or a run.
    /// False when it is too far for this animal, too far aside, or when it lies or
    /// leaps already.
    pub fn leap(&mut self, to: Vec3) -> bool {
        let Some((gathers, _)) = self.leaps_to(to) else { return false };
        self.leap = Some(Leap { to, time: 0.0, gathers, speed: self.speed, flight: None, last: None, free: [(Vec3::ZERO, Vec3::ZERO); 4], plants: [None; 4], gone: [false; 4] });
        true
    }

    /// Seconds until its forefeet would come down at `to` if it leapt now; none if
    /// it cannot. For one that leaps at somebody who runs.
    pub fn lands_in(&self, to: Vec3) -> Option<f32> {
        self.leaps_to(to).map(|l| l.1)
    }

    /// How long it would gather itself for a leap to there, and how long all of it
    /// takes up to the landing.
    fn leaps_to(&self, to: Vec3) -> Option<(f32, f32)> {
        let h = self.plan.hip;
        let off = Quat::from_rotation_y(-self.yaw) * (to - self.at);
        let far = off.with_y(0.0).length() - self.ahead();
        if self.leap.is_some() || self.rests || self.down() > 0.0 || self.sit.part > 0.0 || off.x.atan2(off.z).abs() > 0.8 || far < 0.3 * h {
            return None;
        }
        let springs = self.springs();
        // What it has not gathered yet it does on the way.
        let gathers = (0.10 + 0.22 * (1.0 - self.creep)) * (h / 0.75).sqrt() / (1.0 + self.speed / springs.push);
        let flies = far - self.speed * gathers - self.speed * self.pushes(springs);
        let flight = springs.flight(flies, off.y, self.speed);
        (flies >= 0.2 * h && springs.can(flight, self.speed)).then(|| (gathers, gathers + self.pushes(springs) + flight.time))
    }

    /// How far before it, from its nose-end feet, it can leap at its present speed (m).
    pub fn spring(&self) -> f32 {
        let springs = self.springs();
        springs.reach(self.speed) + self.speed * self.pushes(springs) + self.ahead()
    }

    /// 0 to 1 through a leap, from gathering itself to standing on all feet again.
    pub fn leaping(&self) -> Option<f32> {
        self.leap.map(|l| (l.time / l.ends()).min(1.0))
    }

    /// Whether it leaps and its forefeet have come down on what it leapt at.
    pub fn strikes(&self) -> bool {
        self.leap.is_some_and(|l| l.flight.is_some_and(|f| l.time >= l.gathers + f.push + f.air.time))
    }

    /// Whether it gets about in hops.
    fn hops(&self) -> bool {
        matches!(self.plan.sight, AnimalEye::Bullfrog | AnimalEye::Toad)
    }

    /// Twenty bullfrogs of 0.36 to 0.53 kg left the ground at 2.53 m/s after a push
    /// of 0.158 s, and came 1.05 m far (Olson and Marsh 1998). Five cane toads of
    /// 61 to 124 g hopped 0.14 to 0.39 m, 0.25 m on average, and touched down 0.243 s
    /// after they began to move (Cox and Gillis 2015). A push of 0.10 s and 1.9 m/s
    /// at most follow from that; they were not measured.
    fn springs(&self) -> pounce::Springs {
        match self.plan.sight {
            AnimalEye::Bullfrog => pounce::Springs { push: 2.53, takes: 0.158 },
            AnimalEye::Toad => pounce::Springs { push: 1.9, takes: 0.10 },
            _ => pounce::Springs::of(self.plan.hip),
        }
    }

    /// How much speed a landing leaves it. A frog stops where it comes down.
    fn keeps(&self) -> f32 {
        if self.hops() { 0.05 } else { pounce::KEEPS }
    }

    /// How long leg `i` is when it is straight, foot and all.
    fn straight(&self, i: usize) -> f32 {
        let (leg, b) = (&self.plan.legs[i], &self.plan.bones);
        [leg.upper, leg.lower, leg.cannon, leg.foot].iter().map(|&k| b[k].head.distance(b[k].tail)).sum()
    }

    /// Told to go on, a frog hops, sits, and hops again, half a metre at a time,
    /// farther when it is in a hurry. That length is a guess for one in no hurry:
    /// small ones of 0.15 kg jump 0.37 to 0.55 m at most (Azizi and Roberts 2010).
    /// A toad's 0.25 m is measured. Below a hand's breadth a second they crawl.
    fn hops_on(&mut self, dt: f32, want: &mut Intent) {
        if !self.hops() || self.leap.is_some() || self.grip.is_some() {
            return;
        }
        if want.speed < 0.10 {
            self.waits = 0.0;
            return;
        }
        let speed = std::mem::replace(&mut want.speed, 0.0);
        self.waits -= dt;
        if self.waits > 0.0 || self.speed > 0.02 {
            return;
        }
        // A toad comes down a tenth farther than it aims, and its hop takes less time.
        let (easy, lasts, over, most) = if self.plan.sight == AnimalEye::Toad { (0.225f32, 0.43, 1.12, 0.88) } else { (0.45, 0.60, 1.0, 0.97) };
        let far = easy.max(0.75 * speed).min(most * self.spring());
        let way = flat(self.yaw, 0.0, far);
        if self.leap(self.at + vec3(way.x, 0.0, way.y)) {
            self.waits = (over * far / speed - lasts).max(0.05);
        }
    }

    /// How long the push takes: in a run its feet have less time on the ground.
    fn pushes(&self, springs: pounce::Springs) -> f32 {
        springs.takes / (1.0 + self.speed / springs.push)
    }

    /// How far before its middle the forefeet land.
    fn ahead(&self) -> f32 {
        self.plan.bones[self.plan.legs[0].foot].tail.z + 0.22 * self.plan.hip
    }

    /// Whether it has cropped what is before it and wants to take a step on.
    /// Give it a slow `speed` while this is so; its head may stay down.
    pub fn moves_on(&self) -> bool {
        self.grazer.on()
    }

    /// Which feet carry weight: left front, right front, left hind, right hind.
    pub fn standing(&self) -> [bool; 4] {
        self.feet.map(|f| f.air.is_none() && f.late.off[0] == Vec3::ZERO)
    }

    /// Where the tips of the hooves are.
    pub fn hooves(&self) -> [Vec3; 4] {
        self.feet.map(|f| f.shown())
    }

    fn is_cat(&self) -> bool {
        matches!(self.plan.skin.wild, Some(crate::wild_coat::Wild::Cat(_)))
    }

    fn is_fox(&self) -> bool {
        matches!(
            self.plan.skin.wild,
            Some(crate::wild_coat::Wild::Fox | crate::wild_coat::Wild::FoxCartoon)
        )
    }

    fn is_canid(&self) -> bool {
        matches!(
            self.plan.skin.wild,
            Some(
                crate::wild_coat::Wild::Dog
                    | crate::wild_coat::Wild::Wolf { .. }
                    | crate::wild_coat::Wild::Coyote
                    | crate::wild_coat::Wild::Fox
                    | crate::wild_coat::Wild::FoxCartoon
            )
        )
    }

    fn is_equine(&self) -> bool {
        matches!(self.plan.name, "riding horse" | "zebra")
    }

    /// Puts it somewhere else in the middle of its movement, turned by `turn` about the upright.
    pub fn bring(&mut self, to: Vec3, turn: f32) {
        let was = self.at;
        let q = Quat::from_rotation_y(turn);
        for f in &mut self.feet {
            f.toe = to + q * (f.toe - was);
            f.from = to + q * (f.from - was);
            f.late.off = f.late.off.map(|v| q * v);
            f.seen = (to + q * (f.seen.0 - was), q * f.seen.1);
        }
        for slot in &mut self.prev_front_toe {
            if let Some(p) = slot {
                *p = to + q * (*p - was);
            }
        }
        self.at = to;
        self.yaw += turn;
    }

    /// Move on by `dt`. `ground` gives the height of the ground at x, z.
    pub fn step(&mut self, dt: f32, want: &Intent, ground: impl Fn(Vec2) -> f32) {
        // Leaps, fights, falls and dragging are too fast for the steps of a game, small ones most of all.
        let quick = (0.85 / self.plan.hip).max(1.0).sqrt();
        let wild = self.fall.is_some() || self.grip.is_some() || self.leap.is_some() || self.load.is_some();
        let parts = if wild { (dt * quick / 0.012).ceil().max(1.0) } else { 1.0 };
        for _ in 0..parts as usize {
            self.stride_on(dt / parts, want, &ground);
            self.toes(dt / parts);
            self.reins(dt / parts);
        }
        self.glances(dt, want);
        for (i, up) in self.behind.iter_mut().enumerate() {
            let p = flat(self.yaw, 0.0, -0.6 * i as f32 * self.plan.hip) + vec2(self.at.x, self.at.z);
            *up = toward(*up, ground(p) - self.at.y, 14.0, dt);
        }
        if self.fall.is_some_and(|f| f.falls) {
            self.lies_on(&ground);
        } else {
            (self.round, self.lay) = (None, 0.0);
        }
        let [left, right] = [0.5, -0.5].map(|x| ground(flat(self.yaw, x * self.plan.hip, -1.2 * self.plan.hip) + vec2(self.at.x, self.at.z)));
        self.across = toward(self.across, (left - right) / self.plan.hip, 14.0, dt);
        if self.face.as_mut().is_some_and(|face| !face.step(dt)) {
            self.face = None;
        }
        // It is told every step how far to open its jaws.
        self.gape[2] = 0.0;
    }

    /// In a sharp turn, or as it sets off with something heavy, its body may get away
    /// from a foot. No leg gets longer: the foot comes along.
    fn reins(&mut self, dt: f32) {
        let busy = self.steers > 0.01 || self.load.is_some() || self.leap.is_some();
        self.bound = if busy { 1.0 } else { toward(self.bound, 0.0, 1.0, dt) };
        // On its own way a foot that stands stays where it is, and its toes make up for the rest.
        if self.fall.is_some_and(|f| f.falls) || self.bound < 0.02 {
            self.along = [0.0; 4];
            return;
        }
        let slack = 1.25 - 0.25 * self.bound;
        let b = &self.plan.bones;
        // Quick to say for one that stands on the ground, and not for one that hangs on.
        let near = self.leap.is_none() && self.grip.is_none() && self.plan.legs.iter().zip(&self.feet).all(|(leg, f)| {
            let top = b[leg.upper].head;
            let p = flat(self.yaw, top.x, top.z) + vec2(self.at.x, self.at.z);
            let long: f32 = [leg.upper, leg.lower, leg.cannon, leg.foot].iter().map(|&k| b[k].head.distance(b[k].tail)).sum();
            vec3(p.x, self.at.y + top.y + self.dip.0, p.y).distance(f.shown()) < 0.88 * long
        });
        if near {
            self.along = [0.0; 4];
            return;
        }
        // It hops after the body and does not jump there at once.
        let most = 3.0 * (9.81 * self.plan.hip).sqrt() * dt;
        let pose = self.pose();
        for ((leg, f), along) in self.plan.legs.iter().zip(&mut self.feet).zip(&mut self.along).filter(|((leg, _), _)| !leg.sole) {
            let long: f32 = [leg.upper, leg.lower, leg.cannon, leg.foot].iter().map(|&k| b[k].head.distance(b[k].tail)).sum();
            let off = f.shown() - pose.joints[leg.upper].1;
            let over = off * (1.0 - slack * long / off.length().max(1e-3)).max(0.0);
            let over = over.clamp_length_max(*along + most);
            *along = over.length();
            f.toe -= over;
            f.seen.0 -= over;
        }
    }

    /// The toes follow what the paw does.
    fn toes(&mut self, dt: f32) {
        if self.plan.first_toe().is_none() {
            return;
        }
        let quick = (0.85 / self.plan.hip).max(1.0).sqrt();
        let holds = self.holds();
        // It reaches for something, with its forepaws, to hold it.
        let grabs = self.grip.is_some() && self.leap.is_some_and(|l| l.flight.is_some());
        let leaps = self.leap.is_some_and(|l| l.flight.is_some());
        let lies = self.fallen() > 0.0 || self.down() > 0.0;
        for (i, f) in self.feet.iter_mut().enumerate() {
            let grips = i < 2 && holds && !leaps;
            let stands = f.air.is_none() && !grips && !lies;
            f.flat = toward(f.flat, if stands { 1.0 } else { 0.0 }, 30.0 * quick, dt);
            // X-rays of walking cats: the knuckles bend further and further back while the
            // paw stands, the toes hang in the air, and stretch just before they land.
            let (free, fan, claw) = if i < 2 && (grips || grabs) {
                // (How far they spread and close is a guess.)
                (if grips { -0.45 } else { 0.20 }, 0.30, 1.0)
            } else {
                let s = f.air.unwrap_or(0.0);
                let lands = ease(((s - 0.70) / 0.25).clamp(0.0, 1.0));
                let hangs = if lies { -0.20 } else { -0.40 * (1.0 - lands) + 0.12 * lands };
                (hangs, if leaps && f.air.is_some() { 0.22 } else { 0.10 * f.hold.min(1.0) }, 0.0)
            };
            let stays = FLAT * (1.0 - (-f.roll.max(0.0) / FLAT).exp());
            let rate = 24.0 * quick;
            let t = &mut f.toes;
            // What it does in the air, without what the ground does to it.
            f.free = toward(f.free, free, rate, dt);
            t.bend = f.free * (1.0 - f.flat) + stays * f.flat;
            t.fan = toward(t.fan, fan, rate, dt);
            t.claw = toward(t.claw, claw, rate, dt);
        }
    }

    fn stride_on(&mut self, dt: f32, want: &Intent, ground: &impl Fn(Vec2) -> f32) {
        if self.time == 0.0 {
            // It is put down wherever the ground is.
            self.at.y = ground(vec2(self.at.x, self.at.z));
            for f in &mut self.feet {
                f.toe.y = ground(vec2(f.toe.x, f.toe.z));
                f.seen.0 = f.toe;
            }
            self.prev_front_toe = [Some(self.feet[0].toe), Some(self.feet[1].toe)];
        }
        self.time += dt;
        self.howls(dt, want.head == Head::Howl);
        if let Some((_, told)) = &mut self.near {
            *told += dt;
            if *told > 0.1 { self.near = None }
        }
        self.gapes(dt);
        self.steers = toward(self.steers, if self.holds() { 1.0 } else { 0.0 }, 5.0, dt);
        let h = self.plan.hip;
        // Down takes its time; up goes as fast as it has to.
        let lie = (self.rests || self.ring.0 > 0.02) && self.speed < 0.05 * h && self.sit.part == 0.0;
        let hurry = want.alarm.max(want.speed / (9.81 * h).sqrt()).min(1.0);
        let was = self.rest.ends[1];
        self.curls(dt, hurry);
        self.rest.step(dt, self.lies, lie, h, hurry);
        if self.rest.ends == [1.0; 2] {
            self.set = true;
            // Folded, its feet are where it will put them: out ahead.
            for (leg, f) in self.plan.legs.iter().zip(&mut self.feet) {
                let home = self.plan.bones[leg.foot].tail;
                let p = flat(self.yaw, home.x, home.z + self.lies.ahead * h);
                f.toe = self.at + vec3(p.x, 0.0, p.y);
                f.toe.y = ground(vec2(f.toe.x, f.toe.z));
                f.air = None;
            }
            self.prev_front_toe = [Some(self.feet[0].toe), Some(self.feet[1].toe)];
        } else if self.set {
            // The body comes over them as the hind end gets up.
            let p = flat(self.yaw, 0.0, (was - self.rest.ends[1]) * self.lies.ahead * h);
            self.at += vec3(p.x, 0.0, p.y);
            self.set = self.down() > 0.0;
        }
        if self.fall.is_some_and(|f| f.falls) {
            self.grip = None;
            self.tumbles(dt, want, ground);
            return;
        }
        self.staggers(dt);
        if self.fall.is_some_and(|f| f.falls) {
            return;
        }
        if self.grip.is_some() && self.leap.is_none() {
            self.grips(dt, want, ground);
            return;
        }
        self.seats(dt, hurry);
        self.cocked = toward(self.cocked, 0.0, 6.0, dt);
        let mut want = *want;
        self.hops_on(dt, &mut want);
        let hops = self.hops();
        if let Some(leap) = &mut self.leap {
            leap.time += dt;
            // It gathers itself in its stride, low, and looks where it goes.
            (want.speed, want.turn, want.low) = (leap.speed, 0.0, 1.0);
            if !hops {
                want.head = Head::Look(self.grip.map_or(leap.to, |g| g.bite));
            }
        }
        self.stretches(dt, want.speed > 0.0 || want.turn != 0.0 || want.alarm > 0.5 || self.leap.is_some() || self.rests || self.sits);
        if self.rests || self.down() > 0.0 || self.sits || self.sit.part > 0.0 || self.stretching() {
            (want.speed, want.turn) = (0.0, 0.0);
        }
        self.bolts(&mut want);
        self.bears_load(&mut want);
        want.speed = want.speed.min(self.plan.top());
        let want = &want;
        let hurry = 2.5 + 5.0 * want.alarm;
        self.creep = toward(self.creep, want.low.clamp(0.0, 1.0), if self.leap.is_some() { 14.0 } else { 4.5 }, dt);
        if let Some(g) = &mut self.grip {
            // In the air it has only aimed so far.
            g.told += dt;
            if g.told > 0.1 { self.grip = None }
        }
        if self.leap.is_some_and(|l| l.time >= l.gathers) {
            self.flies(dt, want, ground);
            return;
        }
        if let Some(leap) = &mut self.leap {
            leap.last = Some(self.feet.map(|f| f.shown()));
        }
        let was = self.speed;
        self.speed += (want.speed - self.speed).clamp(-hurry * 1.4 * dt, hurry * dt);
        let gain = (self.speed - was) / (9.81 * dt.max(1e-6));
        self.yaw += want.turn * dt;
        let way = flat(self.yaw, 0.0, 1.0);
        self.at += vec3(way.x, 0.0, way.y) * self.speed * dt;
        self.goes_beside(dt);
        self.alarm = toward(self.alarm, want.alarm, 6.0, dt);

        let froude = self.speed * self.speed / (9.81 * h);
        // It changes up when the next gait pays, and back a little later.
        let now = self.gait.round() as usize;
        let gaits = &self.plan.gaits;
        let gait = if gaits.get(now + 1).is_some_and(|g| froude > g.from) {
            now + 1
        } else if froude < gaits[now].from * 0.73 {
            now - 1
        } else {
            now
        } as f32;
        let rate = self.speed / self.stride();
        self.gait += (gait - self.gait).clamp(-1.6 * rate * dt, 1.6 * rate * dt);
        let moving = self.speed > 0.094 * h;
        let turns = std::mem::replace(&mut self.walks, moving) != moving;
        if moving {
            // Setting off with something in its jaws, it takes quick short steps first.
            let hastes = if self.load.is_some() { ((self.lags - 0.05) / 0.12).clamp(0.0, 1.2) } else { 0.0 };
            self.phase = (self.phase + (1.0 + hastes) * rate * dt).fract();
            let even = self.creep * (1.0 - self.gait).max(0.0);
            self.even += (even - self.even).clamp(-1.6 * rate * dt, 1.6 * rate * dt);
        }
        self.walk(dt, rate, moving, turns, want.turn, ground);
        self.feet_beside(dt, 0, ground);
        self.finds(dt, turns, ground);

        // The body follows the ground under the feet.
        let high = |z: f32| {
            let p = flat(self.yaw, 0.0, z) + vec2(self.at.x, self.at.z);
            ground(p)
        };
        let (fore, hind) = (0.30 * h / 0.85, -0.50 * h / 0.85);
        // A small body answers sooner, as its stride does.
        let quick = (0.85 / h).max(1.0).sqrt();
        let slope = ((high(fore) - high(hind)) / (fore - hind)).atan();
        self.pitch = toward(self.pitch, -slope * 0.85, 7.0 * quick, dt);
        self.at.y = toward(self.at.y, (high(fore) + high(hind)) * 0.5, 9.0 * quick, dt);
        self.lean = toward(
            self.lean,
            (-want.turn * self.speed / 9.81).clamp(-0.3, 0.3),
            5.0 * quick,
            dt,
        );
        // Double-ease push like curl so acceleration onset never kinks the head. A quick one
        // takes the kink away, and both together take the time of a single one at 7.
        self.push[1] = toward(self.push[1], gain, 28.0 * quick, dt);
        self.push[0] = toward(self.push[0], self.push[1], 9.3 * quick, dt);
        self.curl[1] = toward(self.curl[1], self.bent(want.turn), 4.0 * quick, dt);
        self.curl[0] = toward(self.curl[0], self.curl[1], 4.0 * quick, dt);
        // Down as soon as a leg needs it. At a walk it stays about as low as its
        // longest reach asks, stride after stride, and does not fall into each step.
        let need = self.short().max(self.deep());
        let comes = 32.0 * quick;
        let rises = comes * (self.speed / (0.8 * h)).clamp(0.2, 1.0);
        let rises = if moving { rises.min(1.2 * rate) + (rises - rises.min(1.2 * rate)) * self.gait.min(1.0) } else { rises };
        self.drop = toward(self.drop, need, if need < self.drop { rises } else { comes }, dt);
        let bow = if matches!(want.head, Head::Ground | Head::Graze) {
            self.plan.bow
        } else {
            0.0
        };
        self.bow = toward(self.bow, bow, 3.5, dt);
        let crops = want.head == Head::Graze && self.down() == 0.0;
        self.grazer.step(dt, self.grazes, crops, self.speed * dt / h);
        if self.load.is_some() {
            self.tows(dt);
        } else {
            self.carry(dt, want, ground);
        }
        self.settles(dt);
        self.blows(dt, rate);
    }

    fn blows(&mut self, dt: f32, rate: f32) {
        let h = self.plan.hip;
        let way = flat(self.yaw, 0.0, 1.0);
        // Long hair trails behind the speed, and swings against every stride.
        let bob =
            self.between(|g| g.bob[0] * (TAU * g.bob[1] * (self.phase - g.bob[2] - 0.12)).cos());
        let go = 1.0 - (-0.16 * self.speed).exp();
        let gust = (self.time * 1.3).sin() * 0.018 + (self.time * 3.1).sin() * 0.009;
        let to = vec3(-way.x, 0.55, -way.y) * go * 0.42 * h
            + vec3(way.y, 0.0, -way.x) * gust
            + Vec3::Y * bob * (rate * 1.4).min(3.0) * h;
        let (x, v) = &mut self.stream;
        *v += (110.0 * (to - *x) - 11.0 * *v) * dt;
        *x += *v * dt;
    }

    /// The feet find into their stride after a leap, or as it sets off or stops.
    fn finds(&mut self, dt: f32, turns: bool, ground: &impl Fn(Vec2) -> f32) {
        let w = 16.0 * (0.85 / self.plan.hip).max(1.0).sqrt();
        let fold = self.folds();
        let most = 3.0 * self.speed.abs() + 4.0 * (9.81 * self.plan.hip).sqrt();
        for f in &mut self.feet {
            let up = f.air.map_or(0.0, &fold);
            // Also when it only just set off or stopped: the stride jumps every time.
            if turns && !matches!(f.late.was, Some((.., None))) {
                f.late.was = Some((f.seen.0, f.seen.1, None));
            }
            let late = &mut f.late;
            match late.was {
                Some((shown, speed, None)) => {
                    late.off = [shown + speed * dt - f.toe, Vec3::ZERO];
                    late.loose = [f.loose - up, 0.0];
                    late.was = Some((f.toe, speed, Some(dt)));
                }
                Some((toe, speed, Some(before))) => {
                    // Now it shows how fast the stride itself takes the foot along.
                    let own = (f.toe - toe) / before.max(1e-6);
                    // A foothold that moved in between is not a speed: no foot is so fast.
                    late.off[1] = (speed - own).clamp_length_max(most);
                    late.off[0] += late.off[1] * dt;
                    late.was = None;
                }
                None if late.off != [Vec3::ZERO; 2] || late.loose != [0.0; 2] => {
                    let [x, v] = &mut late.off;
                    // Exact, so that long steps in time do not make it swing.
                    let left = (-w * dt).exp();
                    let on = (*v + w * *x) * dt;
                    (*x, *v) = ((*x + on) * left, (*v - w * on) * left);
                    let [y, u] = &mut late.loose;
                    let on = (*u + w * *y) * dt;
                    (*y, *u) = ((*y + on) * left, (*u - w * on) * left);
                    if x.length() < 1e-4 && v.length() < 1e-3 && y.abs() < 1e-3 {
                        *late = Late::default();
                    }
                }
                None => {}
            }
            if f.late.off[0] != Vec3::ZERO {
                let at = f.shown();
                f.late.off[0].y += (ground(vec2(at.x, at.z)) - at.y).max(0.0);
            }
            f.loose = (up + f.late.loose[0]).clamp(0.0, 1.0);
            let now = f.shown();
            f.seen = (now, (now - f.seen.0) / dt.max(1e-6));
        }
    }

    /// How far a front leg gives in, by how far through its swing it is.
    fn folds(&self) -> impl Fn(f32) -> f32 + use<> {
        let slow = if self.plan.paws.is_some() { 0.4 } else { 0.25 };
        move |s| (s / slow).min((1.0 - s) / slow).min(1.0)
    }

    fn walk(&mut self, dt: f32, rate: f32, moving: bool, turns: bool, turn: f32, ground: &impl Fn(Vec2) -> f32) {
        let h = self.plan.hip;
        let quick = (0.85 / h).max(1.0).sqrt();
        let mut duty = match &self.way {
            Some(way) => way.stands(self.pace()),
            None => self.between(|g| g.duty),
        };
        if self.plan.paws.is_some() && moving {
            // No stance is longer than the front legs reach ahead and back.
            let b = &self.plan.bones;
            let leg = self.plan.legs[0];
            let all: f32 = [leg.upper, leg.lower, leg.cannon]
                .iter()
                .map(|&k| b[k].head.distance(b[k].tail))
                .sum();
            let high = 0.93 * (b[leg.upper].head.y - b[leg.foot].head.y);
            let far = 0.85 * (all * all - high * high).max(0.0).sqrt();
            duty = duty.min(2.0 * far * rate / self.speed).max(0.85 * duty);
        }
        let lift = self.between(|g| g.lift) * h;
        // Faster, it pushes off further over the tip of the hoof.
        let push = (0.55 + 0.45 * self.gait.min(1.0)) * self.between(|g| g.tip);
        let tip = 0.4 + 0.6 * self.between(|g| g.tip);
        // Over toes that bend, the heel of the paw comes up further while they stay.
        let over = if self.plan.first_toe().is_some() { 1.7 } else { 1.0 };
        let any_up = self.feet.iter().any(|f| f.air.is_some());
        let mut free = !any_up;
        let (mut lags, way) = (0.0f32, flat(self.yaw, 0.0, 1.0));
        // Turning on the spot, the forefeet would always come before the hind feet.
        let [out, back] = self.steps_out();
        let up = self.steps_up() + back;
        let ahead = [[0.13, out], [-0.05, out], [0.0, up], [0.0, up]].map(|[z, up]| z * h * self.bow.min(1.2) + up);
        let off = [0, 1, 2, 3].map(|i| {
            let home = self.plan.bones[self.plan.legs[i].foot].tail;
            let p = flat(self.yaw, home.x, home.z + ahead[i]) + vec2(self.at.x, self.at.z);
            vec3(p.x, ground(p), p.y).distance(self.feet[i].toe)
        });
        let furthest = off.into_iter().fold(0.0, f32::max);
        // In a quick turn, with feet far off, its steps come quicker. (How much is a guess.)
        let hastes = 1.0 + (furthest / (0.35 * h) - 1.0).clamp(0.0, 1.0) * (2.0 * turn.abs()).min(1.0);
        // Sitting down it takes its time.
        let hastes = if self.comes > 0.0 { 0.75 * hastes } else { hastes };
        let direct_register = self.is_cat() || self.is_fox();
        let raw_turn = turn;
        for i in 0..4 {
            let mut home = self.plan.bones[self.plan.legs[i].foot].tail;
            if i >= 2 && self.is_cat() {
                // A cat that stands with its hind feet behind it walks with them
                // under its hips, and no further ahead: there a leg is too short
                // for its stride, and the body would drop at every step.
                let hip = self.plan.bones[self.plan.legs[i].upper].head.z;
                home.z += (hip + 0.05 * h - home.z).clamp(0.0, 0.12 * h) * (self.speed / (0.6 * h)).min(1.0);
            }
            let mut lands = self.between(|g| g.lands[i]);
            if i < 2 && self.even > 0.0 {
                // Creeping, its steps come evenly.
                let walk = &self.plan.gaits[0].lands;
                let after = (walk[i] - walk[i + 2]).rem_euclid(1.0);
                lands += (pounce::EVEN - after) * self.even;
            }
            let part = (self.phase - lands).rem_euclid(1.0);
            let mut f = self.feet[i];
            if turns {
                f.sooner = if moving && part < duty && f.air.is_none() { SOONER * (duty - part) } else { 0.0 };
            } else if f.air.is_some() {
                f.sooner = (f.sooner - 0.4 * rate * dt).max(0.0);
            }
            let part = part + f.sooner;
            // Where the foot belongs `ahead` of here, and `soon` along the turn.
            let turn = if self.way.is_some() { turn } else { 0.0 };
            let under = |ahead: f32, soon: f32| {
                let p = flat(self.yaw + turn * soon, home.x, home.z)
                    + flat(self.yaw + 0.5 * turn * soon, 0.0, ahead)
                    + vec2(self.at.x, self.at.z);
                vec3(p.x, ground(p), p.y)
            };
            let was = f.air;
            let mut land = under(ahead[i], 0.0);
            if moving {
                f.air = (part >= duty).then(|| (part - duty) / (1.0 - duty));
                // Slowing down, its stride can go back a little. Then the foot waits.
                let step = 3.0 * rate * dt / (1.0 - duty);
                if let Some(s) = was.filter(|&s| s + step < 1.0 && f.air.is_none_or(|now| now < s)) {
                    f.air = Some(s);
                }
                // Halfway through its next stance the foot is under the body.
                let left = f.air.map_or(0.0, |s| (1.0 - s) * (1.0 - duty) / rate);
                let soon = left + 0.5 * duty / rate;
                land = self.foot_beside(under(self.speed * soon, soon), ground);
                // Direct-register hind-into-front paw placement on cats and foxes
                // during slow walks and stalks, smoothly gated by gait and turn reach.
                if direct_register && i >= 2 {
                    if let Some(print) = self.prev_front_toe[i - 2] {
                        let slow = (1.0 - self.gait).clamp(0.0, 1.0);
                        let direct_w = slow * (0.72 + 0.28 * self.creep).clamp(0.0, 1.0);
                        let drift = vec2(print.x - land.x, print.z - land.z).length();
                        let valid = ((0.60 * h - drift) / (0.20 * h)).clamp(0.0, 1.0);
                        let w = direct_w * valid;
                        if w > 0.0 {
                            let target = vec3(print.x, ground(vec2(print.x, print.z)), print.z);
                            land = land.lerp(target, w);
                        }
                    }
                }
                if f.air.is_none() {
                    let gone = vec2(self.at.x - f.toe.x, self.at.z - f.toe.z).dot(way) + home.z;
                    lags = lags.max(gone - (part - 0.5 * duty) / rate * self.speed);
                }
            } else if let Some(s) = f.air {
                f.air = Some(s + hastes * dt / (0.37 * h.sqrt())).filter(|&s| s < 1.0);
            } else if free && self.rest.down() == 0.0 && off[i] >= furthest && off[i] > 0.05 * h {
                // Standing badly: put one foot right at a time, the worst one first.
                f.air = Some(0.0);
                free = false;
            }
            match f.air {
                Some(s) => {
                    if was.is_none() {
                        f.from = f.toe;
                    }
                    if was.is_some() && matches!(f.late.was, Some((.., None))) {
                        f.from = under(-0.5 * duty / rate * self.speed, 0.0);
                    }
                    let s = s.min(1.0);
                    let flying = if moving { lift } else { 0.05 * h };
                    f.toe = f.from.lerp(land, ease(s));
                    f.toe.y = f.toe.y.max(ground(vec2(f.toe.x, f.toe.z)));
                    f.toe.y += flying * (PI * s.powf(0.85)).sin();
                    let k = flying / (0.22 * h);
                    // The hoof folds back as it leaves, and opens to land.
                    let bow = (PI * s.powf(0.7)).sin().max(0.0);
                    // Standing, its heel comes up gently.
                    let push = if moving { push } else { push * ease((s / 0.2).min(1.0)) };
                    let roll = over * push * (1.0 - s).powi(3)
                        + (1.1 + 0.9 * k) * bow * (1.0 - 0.6 * s) * tip
                        - 0.12 * s;
                    // A paw is soft: it hangs from the wrist and folds half as far.
                    let (roll, rate) = match self.plan.paws.is_some() {
                        true => (0.5 * roll, 30.0),
                        // Short legs fold little, or the knee is above the hip.
                        false if !self.tail.is_empty() => (0.42 * roll, 30.0),
                        false => (roll, 60.0),
                    };
                    f.roll = toward(f.roll, roll, rate * quick, dt);
                }
                None => {
                    if moving && matches!(f.late.was, Some((.., None))) {
                        // Down since a part of its stride ago.
                        f.toe = under(self.speed * (0.5 * duty - part) / rate, 0.0);
                    } else if was.is_some() {
                        f.toe = land;
                        f.toe.y = ground(vec2(land.x, land.z));
                        if i < 2 {
                            self.prev_front_toe[i] = Some(f.toe);
                        }
                    }
                    let off = if moving {
                        ((part / duty - 0.72) / 0.28).max(0.0)
                    } else {
                        0.0
                    };
                    let load = if moving {
                        (PI * (part / duty).min(1.0)).sin() * 0.10 * self.gait.min(2.0)
                    } else {
                        0.0
                    };
                    let pad_compress = if self.plan.paws.is_some() {
                        0.055 * (f.hold * (1.0 - 0.3 * self.creep)).clamp(0.0, 1.0)
                    } else {
                        0.025 * f.hold.clamp(0.0, 1.0)
                    };
                    // Outer paws absorb slightly more lateral roll compression in turns.
                    let outer = if i % 2 == 1 {
                        raw_turn.max(0.0)
                    } else {
                        (-raw_turn).max(0.0)
                    };
                    let turn_load = (outer * self.speed / 9.81).clamp(0.0, 0.25) * 0.22;
                    f.roll = toward(
                        f.roll,
                        over * push * off * off - load - pad_compress - turn_load,
                        60.0 * quick,
                        dt,
                    );
                }
            }
            // Faster means more weight on each foot for less time.
            let hard = 0.35 + 0.65 * (self.gait / 2.0).min(1.0);
            let (hold, swing) = match f.air {
                None if moving => ((PI * (part / duty).min(1.0)).sin() * hard + 0.1, 0.0),
                None => (0.2, 0.0),
                Some(s) => (0.0, (PI * s.min(1.0)).sin() * hard),
            };
            f.hold = toward(f.hold, hold, 22.0 * quick, dt);
            f.swing = toward(f.swing, swing, 22.0 * quick, dt);
            self.feet[i] = f;
        }
        self.lags = lags / h;
    }

    /// Head and neck, moved like something with weight.
    fn carry(&mut self, dt: f32, want: &Intent, ground: &impl Fn(Vec2) -> f32) {
        let run = self.between(|g| g.rush);
        let (easy, high) = (self.plan.easy, self.plan.high);
        let easy = [
            easy[0] + 0.22 * run,
            easy[1] + 0.05 * run,
            easy[2] - 0.12 * run,
            0.0,
        ];
        // It looks where it is going before its body gets there.
        let lead = self.bent(want.turn) * 1.3;
        let mut to = match want.head {
            // On its belly it lays its jaw on the ground.
            Head::Easy if self.down() > 0.5 && !self.tail.is_empty() => self.reach(self.low(ground)),
            Head::Easy => easy,
            Head::Up => [high[0], high[1], high[2], 0.0],
            Head::Ground | Head::Graze => self.reach(self.low(ground)),
            Head::Howl => {
                let up = 0.55 + 0.45 * self.howling();
                [high[0] - 0.15 * up, high[1] - 0.35 * up, high[2] - 0.80 * up, 0.0]
            }
            Head::Look(p) => {
                let d = Quat::from_rotation_y(-self.yaw) * (p - self.at)
                    - vec3(0.0, 1.4 - 0.7 * self.creep, 0.47) * self.plan.hip
                    - Vec3::Y * self.dip.0;
                let side = d.x.atan2(d.z).clamp(-2.0, 2.0);
                let up = (d.y / d.length().max(0.1)).asin().clamp(-0.7, 0.6);
                [high[0], high[1], high[2] - up, side]
            }
        };
        if self.creep > 0.0 && matches!(want.head, Head::Easy | Head::Up | Head::Look(_)) {
            // Out ahead at the height of its back, and level.
            let level = high[2] + high[0] + high[1] - to[..3].iter().sum::<f32>();
            let look = if matches!(want.head, Head::Look(_)) { level } else { 0.0 };
            let (one, two) = (easy[0] + 0.50, easy[1] + 0.12);
            let all: f32 = easy[..3].iter().sum::<f32>() - 0.28;
            for (to, low) in to.iter_mut().zip([one, two, all - one - two - look]) {
                *to += (low - *to) * self.creep;
            }
        }
        if matches!(want.head, Head::Easy | Head::Up) {
            to[3] += lead;
            // The head stays level while the body tips under it.
            to[1] += 0.6 * self.tips();
        }
        if !matches!(want.head, Head::Ground | Head::Graze) {
            let up = self.sits_up() + self.bends_back();
            for (to, part) in to.iter_mut().zip([0.35, 0.25, 0.40]) {
                *to += part * up;
            }
        }
        let to = self.bows(to);
        // The head goes down and ahead to help the hind end up.
        let mut to = to;
        let throw = self.rest.throw(self.lies);
        for (to, low) in to.iter_mut().zip(self.reach(0.55)) {
            *to += (low - *to) * throw;
        }
        let to = self.droops(to, ground);
        let w = self.writhes();
        let quick = (5.5 + (7.0 * want.alarm).max(11.0 * w.fury)) / (self.plan.hip / 0.85).sqrt();
        // The body can sink faster than the neck follows. The head rises
        // against it at once, most of the way, so that the lips do not go into
        // the ground and do not jerk.
        let down = matches!(want.head, Head::Ground | Head::Graze);
        if down && self.lips.is_finite() {
            let m = self.mouth(self.neck.map(|n| n.0));
            let arm = vec2(m.x - self.at.x, m.z - self.at.z).length()
                - self.plan.bones[bone::NECK].head.z;
            self.neck[0].0 -= 0.5 * (self.lips - m.y).max(0.0) / arm.max(0.3 * self.plan.hip);
        }
        for ((x, v), to) in self.neck.iter_mut().zip(to) {
            settles(x, v, to, quick, dt);
        }
        self.bears(ground);
        self.lips = if down { self.mouth(self.neck.map(|n| n.0)).y } else { f32::NAN };
    }

    /// How far the neck has to go for the mouth to be at the ground.
    fn low(&self, ground: &impl Fn(Vec2) -> f32) -> f32 {
        let (mut lo, mut hi) = (0.0, 1.25);
        for _ in 0..14 {
            let r = 0.5 * (lo + hi);
            let mut neck = self.reach(r);
            neck[3] = self.grazer.side();
            let m = self.mouth(neck);
            if m.y > ground(vec2(m.x, m.z)) + 0.014 * self.plan.hip + 0.035 * self.plan.hip * self.grazer.side().abs().min(0.2) / 0.2 {
                lo = r
            } else {
                hi = r
            }
        }
        lo
    }

    /// The bends of a neck that goes all the way down.
    fn reach(&self, r: f32) -> [f32; 4] {
        let g = self.plan.graze;
        [g[0] * r, g[1] * r, g[2] * r, 0.0]
    }

    fn mouth(&self, neck: [f32; 4]) -> Vec3 {
        let mut pose = vec![(Quat::IDENTITY, Vec3::ZERO); self.plan.bones.len()];
        self.trunk(&mut pose);
        self.head(&mut pose, neck);
        let (turn, start) = pose[bone::HEAD];
        start + turn * (self.plan.mouth - self.plan.bones[bone::HEAD].head)
    }

    /// How far the body must sink for every standing leg to reach its foot.
    fn short(&mut self) -> f32 {
        let mut need = 0.0f32;
        for i in 0..4 {
            let (leg, f) = (self.plan.legs[i], self.feet[i]);
            // One in the air lets go of the body little by little, and asks
            // again before it comes, so that no footfall jerks it.
            let part = match f.air {
                Some(s) if s < LETS => {
                    need = need.max(f.asks * ease(1.0 - s / LETS));
                    continue;
                }
                // Faster than a walk a leg folds under the body until it lands.
                Some(s) if s <= 1.0 - LETS || self.gait >= 1.0 => continue,
                Some(s) => ease(((s - 1.0) / LETS + 1.0).min(1.0)) * (1.0 - self.gait),
                None => 1.0,
            };
            let b = &self.plan.bones;
            let top = b[leg.upper].head;
            let p = flat(self.yaw, top.x, top.z) + vec2(self.at.x, self.at.z);
            // On its sole, a leg reaches for the ankle, behind the toes.
            let (last, toe) = if leg.sole {
                let back = flat(self.yaw, 0.0, b[leg.foot].tail.z - b[leg.cannon].head.z);
                (leg.cannon, vec2(f.shown().x, f.shown().z) - back)
            } else {
                (leg.foot, vec2(f.shown().x, f.shown().z))
            };
            let bones = [leg.upper, leg.lower, leg.cannon];
            let reach = bones[..if leg.sole { 2 } else { 3 }]
                .iter()
                .map(|&i| b[i].head.distance(b[i].tail))
                .sum::<f32>()
                * if leg.sole { 0.93 } else { 0.965 }
                + b[last].head.y;
            let out = p.distance(toe) * if leg.front { 0.72 } else { 0.9 };
            let can = f.shown().y + (reach * reach - out * out).max(0.0).sqrt();
            // One that is still on its way down asks for less.
            let there = 1.0 - (f.late.off[0].length() / (0.15 * self.plan.hip)).min(1.0);
            let asks = (self.at.y + top.y - can) * there * part;
            self.feet[i].asks = asks;
            need = need.max(asks);
        }
        (need * (1.0 - self.sit.part)).clamp(0.0, 0.3 * self.plan.hip)
    }

    /// How far it lets itself down to creep, and further to wait.
    fn deep(&self) -> f32 {
        if self.creep == 0.0 {
            return 0.0;
        }
        let h = self.plan.hip;
        let goes = (self.speed / (0.3 * h)).min(1.0);
        let down = pounce::WAITS + (pounce::CREEPS - pounce::WAITS) * goes;
        // Its belly stays off the ground.
        self.creep * (down * h).min(self.keel - 0.07 * h).max(0.0)
    }

    /// What a leap left behind dies away.
    fn settles(&mut self, dt: f32) {
        if self.dip == (0.0, 0.0) && self.hush == 0.0 {
            return;
        }
        let h = self.plan.hip;
        let quick = (0.85 / h).max(1.0).sqrt();
        let w = 9.0 * quick;
        settles(&mut self.dip.0, &mut self.dip.1, 0.0, w, dt);
        self.tilts(dt, 0.0, 0.0);
        self.hush = toward(self.hush, 0.0, 6.0 * quick, dt);
        if self.dip.0.abs() + self.dip.1.abs() + self.hush + self.tilt[0].abs() + self.coil[0].abs() < 1e-3 {
            (self.dip, self.hush, self.tilt, self.coil) = ((0.0, 0.0), 0.0, [0.0; 2], [0.0; 2]);
        }
    }

    fn tilts(&mut self, dt: f32, tilt: f32, coil: f32) {
        let quick = 16.0 * (0.75 / self.plan.hip).max(1.0).sqrt();
        for (it, to) in [(&mut self.tilt, tilt), (&mut self.coil, coil)] {
            it[1] = toward(it[1], to, quick, dt);
            it[0] = toward(it[0], it[1], quick, dt);
        }
    }

    /// Push, flight and landing.
    fn flies(&mut self, dt: f32, want: &Intent, ground: &impl Fn(Vec2) -> f32) {
        let Some(mut leap) = self.leap else { return };
        let h = self.plan.hip;
        let (hops, keeps) = (self.hops(), self.keeps());
        let under = |p: Vec3| ground(vec2(p.x, p.z));
        let homes = [0, 1, 2, 3].map(|i| self.plan.bones[self.plan.legs[i].foot].tail);
        let quick = (0.85 / h).max(1.0).sqrt();
        let body = |w: &Self| w.at + Vec3::Y * w.dip.0;
        let flight = *leap.flight.get_or_insert_with(|| {
            // From here it is settled where it goes.
            let springs = self.springs();
            let push = self.pushes(springs);
            let off = (leap.to - self.at).with_y(0.0);
            let way = off.normalize_or(Vec3::Z);
            let total = (off.length() - self.ahead()).max(0.2 * h);
            let rises = leap.to.y - self.at.y + LANDS * h;
            let mut air = springs.flight(total, rises, self.speed);
            for _ in 0..12 {
                let far = (total - 0.5 * (self.speed + air.along) * push).max(0.1 * h);
                air = springs.flight(far, rises - 0.5 * air.up * push, self.speed);
            }
            let miss = (way.x.atan2(way.z) - self.yaw + PI).rem_euclid(TAU) - PI;
            Flown { air, push, way, from: self.at, speed: self.speed, turn: miss, lands: if hops { 0.12 } else { 0.30 * (h / 0.75).sqrt() / (1.0 + 0.5 * air.along / springs.push) } }
        });
        let t = leap.time - leap.gathers;
        let (air, push) = (flight.air, flight.push);
        let was = body(self);
        // Along and up.
        let up_at = push + air.time;
        if hops {
            // The ankles open last as it pushes, and close again before it lands.
            let opens = ((t - 0.35 * push) / (0.65 * push + 0.05)).clamp(0.0, 1.0);
            let closes = ((t - push) / air.time - 0.30) / 0.62;
            self.limp = if t < push { 0.0 } else { toward(self.limp, 1.0, 22.0, dt) };
            self.flung = ease(((t - push) / 0.05).clamp(0.0, 1.0)) * (1.0 - ease(((t - up_at + 0.06) / 0.06).clamp(0.0, 1.0)));
            self.trails = ease(opens) * (1.0 - ease(closes.clamp(0.0, 1.0)));
        }
        let steep = air.up.atan2(air.along);
        let (along, high) = if t < push {
            (flight.speed * t + 0.5 * (air.along - flight.speed) * t * t / push, 0.5 * air.up * t * t / push)
        } else {
            let (x, y) = air.at((t - push).min(air.time));
            let on = (t - up_at).max(0.0);
            // The landing takes some of its speed.
            let slows = (1.0 - keeps) * air.along / flight.lands;
            (0.5 * (flight.speed + air.along) * push + x + air.along * on - 0.5 * slows * on * on, 0.5 * air.up * push + y)
        };
        let yaw = self.yaw;
        self.yaw += flight.turn * dt / up_at * f32::from(u8::from(t < up_at));
        let place = flight.from + flight.way * along;
        (self.at.x, self.at.z) = (place.x, place.z);
        self.at.y = toward(self.at.y, under(self.at), 9.0 * quick, dt);
        if t < up_at {
            let now = flight.from.y + high - self.at.y;
            self.dip = (now, (now - self.dip.0) / dt.max(1e-6));
            let s = (t / up_at).min(1.0);
            self.speed = flight.speed + (air.along - flight.speed) * (t / push).min(1.0);
            // Nose up as it leaves, and down to meet the ground.
            let nose = if t < push { -0.55 * steep } else { -0.55 * steep + (0.55 * steep + 0.34) * ease((t - push) / air.time) };
            // Gathered, stretched out, and gathered again.
            let bent = if t < 0.4 * push { 0.22 } else { -0.24 + 0.50 * ease(((s - 0.45) / 0.55).clamp(0.0, 1.0)) };
            // A frog flies stretched along its way, with a stiff back.
            let (nose, bent) = if hops { (1.5 * nose.min(0.12), 0.2 * bent) } else { (nose, bent) };
            self.tilts(dt, nose, bent);
        } else {
            let on = (t - up_at) / flight.lands;
            self.speed = air.along * (1.0 - (1.0 - keeps) * on);
            let w = 9.0 * quick;
            settles(&mut self.dip.0, &mut self.dip.1, 0.0, w, dt);
            self.tilts(dt, 0.22 * (1.0 - on), 0.30 * (1.0 - on));
        }
        self.hush = toward(self.hush, 1.0, 14.0 * quick, dt);
        // Its legs come straight as it pushes, and give as it lands.
        let deep = if t < up_at { self.deep() * (1.0 - ease((t / push).min(1.0))) } else { self.short() };
        self.drop = toward(self.drop, deep, 24.0 * quick, dt);
        self.creep = toward(self.creep, 0.0, 10.0, dt);

        let now = body(self);
        let moves = (now - was) / dt.max(1e-6);
        let spin = Quat::from_rotation_y(self.yaw - yaw);
        let mid = vec3(0.0, 0.85 * h, -0.05 * h);
        let lean = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.tilt[0]);
        // Where it stands when it is all down.
        let slows = 0.5 * (1.0 + keeps) * air.along * flight.lands;
        let touch = flight.from + flight.way * (0.5 * (flight.speed + air.along) * push + air.along * air.time);
        let end = Quat::from_rotation_y(flight.way.x.atan2(flight.way.z));
        let fold = self.folds();
        let shown = self.feet.map(|f| f.shown());
        for i in 0..4 {
            let mut f = self.feet[i];
            let front = i < 2;
            let home = homes[i];
            // One forefoot comes down a little before the other.
            let first = if i % 2 == 0 { 0.05 } else { -0.05 };
            let (goal, target, from, to) = if front {
                let s = ((t - push) / air.time).clamp(0.0, 1.0);
                // Folded as it leaves, then far out in front.
                let reach = ease((s / 0.6).min(1.0));
                let goal = if t > up_at { vec3(home.x, 0.14 * h, home.z - 0.1 * h) } else { vec3(home.x, (0.36 + 0.16 * reach) * h, home.z + (0.12 + 0.50 * reach) * h) };
                // A frog's lie back along its flanks, then reach down and ahead.
                let goal = if hops && t <= up_at {
                    let long = self.straight(i);
                    let down = ease(((s - 0.30) / 0.60).clamp(0.0, 1.0));
                    vec3(home.x, 0.55 * h, home.z - 0.75 * long).lerp(vec3(home.x, -0.10 * h, home.z + 0.25 * long), down)
                } else {
                    goal
                };
                let to = leap.to + end * vec3(home.x, 0.0, first * h);
                (goal, self.grip.map_or(to, |g| g.paws[i]), push + 0.55 * air.time, up_at)
            } else if t < push && !leap.gone[i] {
                // Under its hips, to push.
                let goal = vec3(home.x, 0.06 * h, home.z + 0.10 * h);
                let to = *leap.plants[i].get_or_insert_with(|| if f.air.is_none() { f.toe } else { flight.from + flight.way * (0.45 * push * self.speed) + end * vec3(home.x, 0.0, home.z + 0.10 * h) });
                (goal, to, 0.0, 0.35 * push)
            } else {
                let s = ((t - push) / air.time).clamp(0.0, 1.0);
                // They trail nearly in line with the back, as in photographs of
                // bounding pumas, and are then drawn up under the belly.
                let goal = vec3(home.x, (-0.10 + 0.52 * ease((s / 0.45).min(1.0))) * h, home.z + (-1.35 + 1.60 * ease(((s - 0.35) / 0.65).max(0.0))) * h);
                // A frog's trail straight behind it, and fold just before it lands.
                let goal = if hops {
                    let hip = self.plan.bones[self.plan.legs[i].upper].head;
                    vec3(0.6 * home.x, hip.y, hip.z - 0.95 * self.straight(i)).lerp(home + Vec3::Y * 0.1 * h, ease(((s - 0.35) / 0.50).clamp(0.0, 1.0)))
                } else {
                    goal
                };
                let to = touch + flight.way * slows + end * vec3(home.x, 0.0, home.z + (0.14 + first) * h);
                (goal, to, up_at - 0.05 * air.time, up_at + (if hops { 0.93 } else { 0.72 } - if hops { first } else { 2.0 * first }) * flight.lands)
            };
            let target = if front && self.grip.is_some() { target } else { target.with_y(under(target)) };
            let goal = lean * (goal - mid) + Vec3::Y * mid.y + end * vec3(0.0, 0.0, mid.z);
            let (rel, vel) = &mut leap.free[i];
            if t - dt < 0.0 {
                (f.toe, f.late, f.aside) = (f.shown(), Late::default(), [Vec3::ZERO; 2]);
                // What it was doing goes on.
                let before = leap.last.map_or(f.toe, |l| l[i]);
                *rel = f.toe - was;
                *vel = if f.air.is_some() { (f.toe - before) / dt.max(1e-6) - moves } else { -moves };
                f.air = f.air.or(if front { Some(0.0) } else { None });
                f.late.loose[0] = f.loose - f.air.map_or(0.0, &fold);
            }
            let hip = now + lean * (self.plan.bones[self.plan.legs[i].upper].head - mid) + Vec3::Y * mid.y;
            let stands = f.air.is_none();
            // Landed at a run, it lifts them again as it passes over them.
            let passed = front && t > up_at && (hip - f.toe).dot(flight.way) > 0.62 * h;
            let lets_go = passed && stands || !front && t < up_at && (t >= push || f.toe.distance(hip) > if hops { 0.96 * self.straight(i) } else { 1.25 * hip_high(&self.plan, i) }) && stands;
            if stands && !lets_go {
                *rel = f.toe - now;
                *vel = -moves;
                f.roll = toward(f.roll, if !front && t < push { 0.9 * t / push } else { 0.0 }, 30.0 * quick, dt);
                (f.hold, f.swing) = (toward(f.hold, 1.0, 22.0 * quick, dt), toward(f.swing, 0.0, 22.0 * quick, dt));
                self.feet[i] = f;
                continue;
            }
            if lets_go {
                f.air = Some(0.0);
                leap.gone[i] = true;
            }
            // It swings like something with weight, seen from the body.
            let w = 17.0 * quick;
            *rel = spin * *rel;
            *vel += ((goal - *rel) * w * w - *vel * 2.0 * w) * dt;
            *rel += *vel * dt;
            let part = ((t - from) / (to - from).max(1e-3)).clamp(0.0, 1.0);
            let comes = !leap.gone[i] || !front && t >= push && !lets_go;
            let part = if comes { ease(part) } else { 0.0 };
            f.toe = (now + *rel).lerp(target, part);
            let least = under(f.toe);
            f.toe.y = f.toe.y.max(least);
            // Its joints let go little by little, and lock again as it lands.
            let s = f.air.unwrap_or(0.0);
            let s = s + (0.5 - s).clamp(-4.0 * quick * dt, 4.0 * quick * dt);
            f.air = (part < 1.0).then(|| s + (1.0 - s) * part);
            f.late.loose[0] *= (-16.0 * quick * dt).exp();
            f.loose = (f.air.map_or(0.0, &fold) + f.late.loose[0]).clamp(0.0, 1.0);
            f.roll = toward(f.roll, 0.75 * (1.0 - part) * (2.0 * s).min(1.0) - 0.10 * part, 24.0 * quick, dt);
            (f.hold, f.swing) = (toward(f.hold, 0.0, 22.0 * quick, dt), toward(f.swing, 0.7, 22.0 * quick, dt));
            self.feet[i] = f;
        }
        for f in &mut self.feet {
            f.seen = (f.shown(), (f.shown() - f.seen.0) / dt.max(1e-6));
        }
        self.carry(dt, want, ground);
        self.blows(dt, 0.0);
        leap.flight = Some(flight);
        if t >= up_at && self.grip.is_some() {
            // It has them.
            self.leap = None;
        } else if t >= up_at + flight.lands {
            self.leap = None;
            // It goes on from the feet that came down last.
            let on = if self.feet[0].air.is_some() || self.feet[1].air.is_some() { 2 } else { 0 };
            self.phase = (self.between(|g| g.lands[on]) + 0.03).rem_euclid(1.0);
            for (f, was) in self.feet.iter_mut().zip(shown) {
                let speed = (f.toe - was) / dt.max(1e-6);
                f.late.was = Some((f.toe, speed, None));
            }
        } else {
            self.leap = Some(leap);
        }
    }

    /// 1 for a tail long enough to be carried, 0 for a stub such as a lynx's.
    fn brush(&self) -> f32 {
        let b = &self.plan.bones[bone::TAIL];
        f32::from(u8::from(b.head.distance(b.tail) > 0.3 * self.plan.hip))
    }

    fn joint(&self, pose: &mut [Joint], id: usize, bend: Quat) {
        let b = &self.plan.bones;
        let up = b[id].parent.unwrap_or(id);
        let (turn, start) = pose[up];
        pose[id] = (turn * bend, start + turn * (b[id].head - b[up].head));
    }

    fn trunk(&self, pose: &mut [Joint]) {
        let h = self.plan.hip;
        let ph = self.phase;
        let go = (self.speed / (0.6 * h)).min(1.0) * (1.0 - self.hush);
        let wave = |k: f32, at: f32| (TAU * k * (ph - at)).cos();
        // Lowest when the legs are loaded, highest in the air.
        let bob = -go * self.between(|g| g.bob[0] * wave(g.bob[1], g.bob[2]));
        let rock = -go * self.between(|g| g.rock[0] * wave(g.rock[1], g.rock[2]));
        // Subtle traveling S-wave (lateral) and dorsoventral wave across PELVIS -> LOIN -> CHEST.
        let flex = if self.is_cat() {
            1.0
        } else if self.is_canid() {
            0.45
        } else {
            0.0
        };
        let sway_lag = 0.085 * flex;
        let arch_lag = 0.075 * flex;
        let sway_amp = go * self.between(|g| g.sway);
        let sway_pelvis = sway_amp * wave(1.0, 0.32 - sway_lag);
        let sway = sway_amp * wave(1.0, 0.32);
        let sway_chest = sway_amp * wave(1.0, 0.32 + sway_lag);
        let arch_pelvis = 0.02
            + self.coil[0]
            + go * self.between(|g| g.arch[0] * (wave(1.0, g.arch[1] - arch_lag) + 0.12));
        let arch_chest = 0.02
            + self.coil[0]
            + go * self.between(|g| g.arch[0] * (wave(1.0, g.arch[1] + arch_lag) + 0.12));
        let breath = 0.004 * (self.time * (1.6 + 2.0 * self.gait)).sin();

        let w = self.writhes();
        let arch_pelvis = arch_pelvis + w.arch;
        let arch_chest = arch_chest + w.arch;
        let [fore, hind] = self.rest.ends;
        let kneel = ((fore - hind) * self.keel / (0.95 * h)).atan();
        let turn = Quat::from_rotation_y(self.yaw)
            * Quat::from_rotation_x(self.pitch + w.pitch + rock - self.tips() + 0.13 * self.bow + kneel + self.tilt[0])
            * Quat::from_rotation_z(self.lean + sway * 0.8 + self.over());
        let pivot = vec3(0.0, 0.0, 0.0);
        let mid = vec3(0.0, 0.85 * h, -0.05 * h);
        let lift = vec3(0.0, (bob - 0.045 * self.bow) * h - self.drop + self.dip.0, 0.0)
            - Vec3::Y * (0.5 * (fore + hind) * (self.keel - 0.012 * h));
        let still = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch);
        let place = |p: Vec3| self.at + lift + still * (mid - pivot) + turn * (p - mid);
        let b = &self.plan.bones;
        // The loin leads: chest and pelvis bend away from it with traveling phase lag.
        pose[bone::LOIN] = (turn, place(b[bone::LOIN].head));
        let hips = Quat::from_rotation_x(-arch_pelvis)
            * Quat::from_rotation_y(sway_pelvis * 1.5 - 0.45 * self.curl[0] - 0.5 * w.curl)
            * Quat::from_rotation_z(sway_pelvis * 1.6);
        pose[bone::PELVIS] = (turn * hips, place(b[bone::PELVIS].head));
        self.joint(
            pose,
            bone::CHEST,
            Quat::from_rotation_x(arch_chest * 0.55 + breath)
                * Quat::from_rotation_y(0.55 * self.curl[0] - sway_chest + 0.5 * w.curl),
        );
        self.sat(pose);
        self.stretched(pose);
    }

    fn head(&self, pose: &mut [Joint], n: [f32; 4]) {
        let go = (self.speed / (0.6 * self.plan.hip)).min(1.0) * (1.0 - self.hush);
        let walk = (1.0 - self.gait).max(0.0) * go;
        let run = self.between(|g| g.rush) * go;
        let nod = 0.045 * walk * (TAU * (2.0 * self.phase - 0.35)).cos()
            + 0.10 * run * (TAU * (self.phase - 0.20)).cos();
        let bend = |down: f32, side: f32| Quat::from_rotation_y(side) * Quat::from_rotation_x(down);
        let w = self.writhes();
        let twist = |k: usize| {
            let b = self.plan.bones[k];
            Quat::from_axis_angle((b.tail - b.head).normalize_or(Vec3::Z), w.twist)
        };
        self.joint(pose, bone::NECK, bend(n[0] + nod, n[3] * 0.34 + w.kink[0]) * twist(bone::NECK));
        self.joint(pose, bone::NAPE, bend(n[1], n[3] * 0.30 + w.kink[1]) * twist(bone::NAPE));
        // Roaring or yawning it tips its head back. (One that bites aims with its teeth.)
        let back = if self.leap.is_some() || self.grip.is_some() { 0.0 } else { 0.32 * crate::jaws::wide(self.gape[0]) };
        self.joint(pose, bone::HEAD, bend(n[2] - nod - back, n[3] * 0.36 + w.kink[2]) * Quat::from_rotation_z(self.cocked + w.roll));
    }

    /// The animal as it is now. See [`crate::Body::posed`].
    pub fn pose(&self) -> Pose {
        let mut pose = vec![(Quat::IDENTITY, Vec3::ZERO); self.plan.bones.len()];
        self.trunk(&mut pose);
        let mut neck = self.neck.map(|n| n.0);
        // The next tuft, and the pluck that tears it off.
        let pluck = self.grazer.pluck();
        neck[0] -= 0.045 * pluck;
        neck[2] -= 0.120 * pluck;
        neck[3] += self.grazer.side();
        self.head(&mut pose, neck);
        if self.ring.0 > 0.0 {
            self.rings(&mut pose);
        }
        for (id, side) in [(bone::EAR_L, 1.0f32), (bone::EAR_R, -1.0)] {
            // Ears turn on their own, one at a time, and lie back in a run.
            let beat = self.time * 0.45 + side * 0.23 + self.plan.seed as f32 * 0.37;
            let own = dice(
                self.plan.seed,
                beat.floor() as i64 as u64 + if side > 0.0 { 500 } else { 900 },
            );
            let flick = (beat.fract() * 7.0).min(1.0) * ((1.0 - beat.fract()) * 7.0).min(1.0);
            // A cat's were measured as they stand when it looks at something.
            // Nor do gills hang.
            let aside = if self.plan.masked().is_some() || self.plan.sight == AnimalEye::Axolotl { 0.0 } else { 1.0 };
            let turned = side * (0.55 * (own - 0.35) * flick + 0.25 * aside) * (1.0 - self.alarm);
            let back = (-0.55 * self.between(|g| g.rush)).min(-0.8 * self.writhes().fury);
            // At ease most ears hang out to the sides; a squirrel's and a hare's stand.
            let hang = match self.plan.name {
                "red squirrel" => 0.05,
                "snowshoe hare" => 0.10,
                _ => 0.35,
            };
            // An ear that hangs only swings.
            let free = if self.plan.skin.dog.is_some_and(|d| d.fold.is_some()) { 0.25 } else { 1.0 };
            let (turned, back) = (turned * free, back * free);
            let hangs = hang * free * aside * (1.0 - self.alarm);
            let own = Quat::from_rotation_x(back) * Quat::from_rotation_y(turned) * Quat::from_rotation_z(-side * hangs);
            self.joint(
                &mut pose,
                id,
                self.face.as_ref().map_or(own, |face| face.ear(id - bone::EAR_L, own, [turned, back, hangs])),
            );
            // One it lies on folds under its head.
            if self.fallen() > 0.0 {
                let bone = self.plan.bones[id].tail - self.plan.bones[id].head;
                let (turn, at) = pose[id];
                let least = self.ground_at(at + turn * bone) + 0.02 * self.plan.hip;
                pose[id].0 = hunt::lifted(turn, bone, least - at.y, self.yaw, 0.0);
            }
        }
        // Angular-momentum tail counterbalance whip for cats, foxes, and dogs
        // during turns (`curl`, `lean`), acceleration (`push`), and leaps.
        let whip_species = if self.is_cat() || self.is_fox() {
            1.0
        } else if self.is_canid() {
            0.7
        } else {
            0.0
        };
        // On a left turn (turn > 0): curl[0] > 0 and lean < 0.
        // Because the tail extends along -Z, +Y yaw swings the tail tip toward -X
        // (outward right), so +k_yaw * curl and -k_lean * lean reinforce (matching drag()).
        let tail_whip_lat =
            (whip_species * (0.55 * self.curl[0] - 0.85 * self.lean)).clamp(-0.75, 0.75);
        let tail_whip_acc = (whip_species * (-0.35 * self.push[0])).clamp(-0.45, 0.45);
        // The tail hangs and flicks; in alarm it goes up like a flag.
        let beat = self.time * 0.31 + self.plan.seed as f32 * 0.61;
        // A wild dog does not flick at flies: its tail only sways a little.
        let flick = if self.plan.is_dog() {
            0.22 * (self.time * 1.7 + self.plan.seed as f32).sin()
        } else {
            (1.0 - (beat.fract() * 6.0 - 1.0).abs()).max(0.0) * (self.time * 26.0).sin()
        };
        let wag = 0.35 * flick * (1.0 - self.alarm) + 0.3 * self.alarm * (TAU * self.phase).sin();
        self.joint(
            &mut pose,
            bone::TAIL,
            Quat::from_rotation_y(tail_whip_lat * 0.45)
                * Quat::from_rotation_z(wag)
                // A creeping cat keeps its long tail off the ground, out behind,
                // and a fox's brush trails after it through the air.
                * Quat::from_rotation_x(
                    0.05
                        + self.plan.flag * self.alarm
                        + tail_whip_acc * 0.30
                        + if self.plan.tail_bones().is_empty() {
                            (0.4 * self.creep + 0.9 * self.hush) * self.brush()
                        } else {
                            0.16 * self.creep
                        },
                ),
        );
        if self.sit.part > 0.0 {
            self.tucks(&mut pose, bone::TAIL);
        }
        if (self.down() > 0.0 || self.stretching()) && self.tail.is_empty() {
            self.trails(&mut pose, bone::TAIL);
        }
        if self.ring.0 > 0.0 {
            self.wraps(&mut pose, bone::TAIL, 0, self.plan.tail_bones().len());
        }
        if !self.tail.is_empty() {
            self.drag(&mut pose);
        }
        // A long one swings from side to side in a slow wave that runs down it,
        // and in a run it stretches out behind.
        let long = self.plan.tail_bones();
        let count = long.len() as f32;
        let run = self.between(|g| g.rush).min(1.0).max(self.creep);
        // Reared up, it does not drag its tail through the ground, but holds it out
        // for balance, bent little by little.
        let rears = (-self.tilt[0]).max(0.0) * 0.95;
        let ahead = Quat::from_rotation_y(self.yaw) * Vec3::Z;
        let steers = 0.9 * self.steers;
        for (i, id) in long.enumerate().filter(|_| self.tail.is_empty()) {
            let t = (i as f32 + 1.0) / count;
            let seg_scale = 0.35 + 0.65 * t;
            let swing =
                (self.time * 1.15 - 1.5 * t + self.plan.seed as f32).sin() * (0.05 + 0.09 * t)
                    + steers * 0.14 * (self.time * 4.3 - 2.2 * t).sin()
                    + tail_whip_lat * 0.55 * seg_scale;
            let curl = (self.time * 0.7 - 1.1 * t).sin() * 0.07 * t
                + tail_whip_acc * 0.35 * seg_scale;
            let rest = self.plan.bones[id];
            let was = self.plan.bones[rest.parent.unwrap_or(id)];
            let fall = |b: crate::plan::Bone| (b.head.y - b.tail.y).atan2(b.head.z - b.tail.z);
            // Out of the bend it has at rest.
            // A trunk hangs whatever the pace.
            let level = if rest.parent.is_some_and(|p| p < bone::LEGS && p != bone::TAIL) || self.plan.name == "elephant" {
                0.0
            } else {
                run * 0.75 * (fall(was) - fall(rest))
            };
            self.joint(
                &mut pose,
                id,
                Quat::from_rotation_y(swing) * Quat::from_rotation_x(curl - level + if i < 4 { 0.25 * rears } else { 0.0 } + if i < 2 { 0.13 * self.creep } else { 0.0 }),
            );
            if self.sit.part > 0.0 {
                self.tucks(&mut pose, id);
            }
            if self.down() > 0.0 || self.stretching() {
                self.trails(&mut pose, id);
            }
            // It lies on the ground rather than go through it.
            let bone = rest.tail - rest.head;
            let (turn, at) = pose[id];
            let end = at + turn * bone;
            let back = ((self.at - end).dot(ahead) / (0.6 * self.plan.hip)).clamp(0.0, 3.999);
            let [a, b] = [0, 1].map(|k| self.behind[back as usize + k]);
            let aside = (end - self.at).dot(Vec3::Y.cross(ahead)) * self.across;
            let floor = self.at.y + a + (b - a) * back.fract() + aside + 0.045 * self.plan.hip;
            pose[id].0 = hunt::lifted(turn, bone, floor - at.y, self.yaw, self.steers);
            if self.ring.0 > 0.0 {
                self.wraps(&mut pose, id, i + 1, count as usize);
            }
        }
        if let Some(jaw) = self.plan.jaw() {
            self.joint(&mut pose, jaw, Quat::from_rotation_x(self.gape[0]));
            self.plan.opens(&mut pose, crate::jaws::wide(self.gape[0]));
            self.plan.grins(&mut pose, &self.lips());
        }
        self.plan.sees(&mut pose, crate::jaws::wide(self.gape[0]), &self.glance());
        for i in 0..4 {
            self.leg(&mut pose, i);
            if i == 0 && self.wash.up.part > 0.0 {
                self.wipes(&mut pose);
            }
            self.plan.spread(&mut pose, i, &self.feet[i].toes);
        }
        Pose {
            joints: pose,
            stream: self.stream.0,
            effort: Effort {
                hold: self.feet.map(|f| f.hold.min(1.0)),
                swing: self.feet.map(|f| f.swing.min(1.0)),
                back: 0.12 + 0.6 * self.between(|g| g.rush),
                neck: 0.15 + 0.3 * self.between(|g| g.rush) + 0.3 * self.alarm,
            },
        }
    }

    /// A heavy tail of many bones: it swings behind the hips, each part a
    /// little later than the one before it, and never sinks into the ground.
    fn drag(&self, pose: &mut [Joint]) {
        let b = &self.plan.bones;
        let go = (self.speed / (0.6 * self.plan.hip)).min(1.0) * (1.0 - self.hush);
        let body = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch);
        let up =
            |p: Vec3| p.y - (self.at.y - self.pitch.tan() * (body.inverse() * (p - self.at)).z);
        let slow = (self.time * 0.35 + self.plan.seed as f32).sin();
        for (k, &(id, least)) in self.tail.iter().enumerate() {
            let k = k as f32;
            let swing = go
                * (0.10 + 0.075 * k)
                * (1.0 - 0.5 * self.between(|g| g.rush))
                * (TAU * (self.phase - 0.32 - 0.11 * k)).cos();
            let turn = swing + (1.0 - go) * 0.035 * k * slow - 0.9 * k * self.lean;
            let parent = b[id].parent.unwrap_or(id);
            let (base, start) = pose[parent];
            let at = start + base * (b[id].head - b[parent].head);
            let bone = b[id].tail - b[id].head;
            let mut to = body * Quat::from_rotation_y(turn);
            // Held up as far as the hips are, and lifted off the ground.
            let tip = to * bone;
            let deep = least - up(at + tip);
            if deep > 0.0 {
                let long = bone.length();
                let high = (tip.y + deep).min(0.98 * long);
                let flat = vec3(tip.x, 0.0, tip.z).normalize() * (long * long - high * high).sqrt();
                to = Quat::from_rotation_arc(tip / long, (flat + Vec3::Y * high) / long) * to;
            }
            pose[id] = (to, at);
        }
    }

    fn leg(&self, pose: &mut [Joint], i: usize) {
        let b = &self.plan.bones;
        let leg = self.plan.legs[i];
        let foot = &self.feet[i];
        // A sole peels off the ground from the heel, over toes that stay.
        let bent = if leg.sole {
            0.4 * foot.roll
        } else if self.plan.name == "llama" {
            // The long pad bears weight under both distal phalanges. Keep
            // it level under load, then let the heel lift at push-off.
            foot.roll.max(0.0)
        } else {
            foot.roll
        };
        let up = self.stands();
        // The long ankle of a frog comes into line with the leg as that stretches,
        // and so do the toes once they are off the ground.
        let (bent, rolls) = if self.hops() && !leg.front {
            let of = pose[bone::PELVIS];
            let hip = of.1 + of.0 * (b[leg.upper].head - b[bone::PELVIS].head);
            let line = up.inverse() * (foot.shown() - hip);
            let rest = b[leg.cannon].tail - b[leg.cannon].head;
            let [to, from] = [line, rest].map(|v| ((-v.y).atan2(v.z) + FRAC_PI_2).rem_euclid(TAU) - FRAC_PI_2);
            let part = self.trails;
            ((to - from) * part * self.limp, (to - from) * part)
        } else {
            (bent, foot.roll)
        };
        // As they close they swing out to the side, and not down below it.
        let out = b[leg.upper].tail.x.signum() * 1.15 * self.flung * (PI * self.trails).sin();
        let up = up * Quat::from_rotation_z(if leg.front { 0.0 } else { out });
        let hoof = up * Quat::from_rotation_x(bent);
        let knuckle = self.plan.knuckle(i, foot.shown(), hoof, foot.toes.bend);
        let heel = up * Quat::from_rotation_x(rolls);
        let ankle = if leg.sole {
            knuckle - heel * (b[leg.cannon].tail - b[leg.cannon].head)
        } else {
            knuckle
        };

        // Seen from the top of the leg: how far it leans from where it stands,
        // and how much shorter it is.
        let of = if leg.front { bone::CHEST } else { bone::PELVIS };
        let base = pose[of];
        let top = leg.blade.unwrap_or(leg.upper);
        let high = base.1 + base.0 * (b[top].head - b[of].head);
        let to = base.0.inverse() * (ankle - high);
        let last = if leg.sole { leg.cannon } else { leg.foot };
        let rest = b[last].head - b[top].head;
        let turned = to.z.atan2(-to.y) - rest.z.atan2(-rest.y);
        let short = 1.0 - to.length() / rest.length();
        // Learned from real horses, and the same in every gait to two degrees:
        // the bones inside the body take half of the swing, and come up with
        // the folding leg. Those below only have to meet the hoof.
        let [half, up] = if leg.front {
            [0.54, 0.70]
        } else {
            [0.46, 0.43]
        };
        let ease = (half * turned + up * short).clamp(-0.75, 0.95);
        if let Some(blade) = leg.blade {
            // Lying, it has let go of its shoulder blades.
            let lets = 1.0 - self.rest.ends[usize::from(!leg.front)];
            self.joint(pose, blade, Quat::from_rotation_x(-ease * lets));
            // Dorsal scapula vertical plunge: un-gated from creep-only on cats so
            // loaded forelimbs glide visibly through every walk/stalk stride, with
            // subtler rise on dogs/canids and horses.
            let plunge = if self.is_cat() {
                0.015 * self.creep + 0.038 * foot.hold * (0.45 + 0.55 * self.creep)
            } else if self.is_canid() || self.is_equine() {
                (0.012 + 0.020 * self.creep) * foot.hold
            } else {
                (0.02 + 0.035 * foot.hold) * self.creep
            };
            pose[blade].1 += base.0 * Vec3::Y * (plunge * lets * self.plan.hip);
        }
        self.joint(pose, leg.upper, Quat::IDENTITY);
        let start = pose[leg.upper].1;
        let base = base.0;
        let to = base.inverse() * (ankle - start);

        // Legs that sprawl have no upright plane to bend in.
        let sprawls = matches!(self.plan.sight, AnimalEye::Axolotl | AnimalEye::Toad) || self.hops() && !leg.front;
        if sprawls && self.fallen() == 0.0 && self.sit.part == 0.0 {
            self.spreads(pose, leg, base, start, to, heel, hoof);
            let sunk = self.rest.ends[usize::from(!leg.front)];
            if sunk > 0.0 {
                self.fold(pose, leg, sunk);
            }
            return;
        }
        // Bones only bend in the plane of the leg, which leans out to the side.
        let chain = [leg.upper, leg.lower, leg.cannon];
        let bones = chain.map(|k| b[k].tail - b[k].head);
        let used = if leg.sole { 2 } else { 3 };
        let wide: f32 = bones[..used].iter().map(|v| v.x).sum();
        let deep = -(to.x * to.x + to.y * to.y - wide * wide).max(1e-6).sqrt();
        let side = to.y.atan2(to.x) - deep.atan2(wide);
        // A paw laid over a back is as high as the shoulder. Straight ahead of it
        // the plane of the leg could be any, and would spin: it stays upright.
        let low = 0.12 * self.plan.hip;
        let (side, down) = if self.plan.paws.is_some() && leg.front && -to.y < low {
            let least = 0.3 * low;
            let under = least + (low - least) * ((-to.y - low) / (low - least)).exp();
            let way = vec2(to.x, -under).normalize();
            (way.y.atan2(way.x) + FRAC_PI_2 - wide.atan2(under), to.x * way.x + to.y * way.y)
        } else {
            (side, -deep)
        };
        let side = Quat::from_rotation_z(side);
        let (side, mut to) = if leg.front && self.plan.paws.is_some() && self.hush > 0.0 {
            // Arms that hold on reach ahead at the height of the shoulder, and
            // over it, where a leg that only leans aside would turn over.
            // Letting go, it leans again only once the paw is well below.
            let level = self::ease(((to.y / to.length().max(1e-6) + 0.85) / 0.35).clamp(0.0, 1.0));
            let part = self.hush.max(level * (20.0 * self.hush).min(1.0));
            let reach = ahead_of(vec3(0.0, -0.2, 0.98).normalize(), to, wide, side, part);
            // Upright under a high paw, the plane misses it a little.
            let off = down + (side.inverse() * to).y;
            let to = reach.inverse() * to;
            (reach, vec2(to.z, off * (1.0 - part) - to.y))
        } else if self.plan.paws.is_some() && !leg.sole && self.hush > 0.0 {
            // So does a hind leg of one that stands up against its prey: its foot can
            // pass right behind the hip, seen along the back.
            let reach = ahead_of(vec3(0.0, -0.9, 0.43).normalize(), to, wide, side, self.hush);
            let to = reach.inverse() * to;
            (reach, vec2(to.z, -to.y))
        } else {
            (side, vec2(to.z, down))
        };
        // Lean ahead from straight down, and length, in that plane.
        let [upper, lower, cannon] = bones.map(|v| (v.z.atan2(-v.y), vec2(v.z, v.y).length()));
        let along = |(lean, long): (f32, f32)| vec2(lean.sin(), lean.cos()) * long;
        let left = |to: Vec2, t: f32| to - along((upper.0 + t, upper.1));
        // The two bones below straighten softly, never with a snap, and the upper
        // bone goes further along for the rest. Under weight the knee of a front
        // leg locks, so there the upper bone alone gives, like a spring.
        let reach = (lower.1 + cannon.1) * 0.9995;
        let aim = to.x.atan2(to.y) - upper.0;
        let off = |to: Vec2, t: f32| {
            let far = to.length();
            let cos = (upper.1 * upper.1 + far * far - t * t) / (2.0 * upper.1 * far);
            cos.clamp(-1.0, 1.0).acos()
        };
        let soft = 0.05;
        if self.plan.paws.is_some() && !leg.sole && !leg.front {
            // A hind leg left behind the body comes straight softly too.
            let (all, soft) = (upper.1 + reach, 0.02);
            let over = to.length() / all - 1.0 + soft;
            if over > 0.0 {
                to *= (1.0 - soft * (-over / soft).exp()) * all / to.length();
            }
        }
        let mut far = left(to, ease).length() / reach;
        let mut ease = ease;
        if self.plan.paws.is_some() && !leg.sole {
            // Above a paw the last bone is short. It bends this far, softly,
            // and the upper bone folds the leg for the rest.
            let cos = 0.9f32.cos();
            let least = (lower.1 * lower.1 + cannon.1 * cannon.1 + 2.0 * lower.1 * cannon.1 * cos)
                .sqrt()
                / reach;
            let give = 0.015;
            far = least
                + give
                    * ((far - least) / give)
                        .min(30.0)
                        .exp()
                        .ln_1p()
                        .max((far - least) / give);
            let wide = off(to, far * reach);
            // Elbows stay behind the line to the paw, knees ahead of it.
            ease = if leg.front { aim - wide } else { aim + wide };
        }
        if far > 1.0 - soft {
            let far = 1.0 - soft * (-(far - 1.0 + soft) / soft).exp();
            let wide = off(to, far * reach);
            ease = if ease < aim { aim - wide } else { aim + wide };
        }
        let mut slack = 0.0f32;
        if leg.sole {
            // On its soles, two bones are all there is to meet the heel.
            // Nearly straight, they give a little and do not snap.
            let all = upper.1 + lower.1;
            let far = to.length() / all;
            let over = far - 1.0 + soft;
            let far = if over > 0.0 {
                1.0 - soft * (-over / soft).exp()
            } else {
                far
            };
            to *= far * all / to.length();
            let wide = off(to, lower.1);
            ease = if leg.front { aim - wide } else { aim + wide };
        } else if leg.front {
            // It breaks as the hoof leaves the ground and is straight again
            // before it lands, and an animal on its way down is on its knees.
            let up = foot.loose;
            let locked = (1.0 - up * up * (3.0 - 2.0 * up)) * (1.0 - self.rest.ends[0]).powi(4);
            let mut to = to;
            if self.plan.paws.is_some() {
                // A leg stretched out for the ground comes straight softly.
                let (all, soft) = (upper.1 + reach, 0.02);
                let over = to.length() / all - 1.0 + soft;
                if over > 0.0 {
                    to *= (1.0 - soft * (-over / soft).exp()) * all / to.length();
                }
            }
            ease += (aim - off(to, reach) - ease) * locked;
            if self.plan.paws.is_some() {
                slack = 0.02 * (1.0 - locked);
            }
        }
        let rest = left(to, ease);
        // A wrist that comes off the ground stretched out starts to bend before the leg is
        // short enough to need it, or it would bend all at once.
        let over = rest.length() / reach - 1.0 + slack;
        let long = if over > 0.0 && slack > 1e-5 { reach * (1.0 - slack * (-over / slack).exp()) } else { rest.length() };
        let far = long
            .clamp((lower.1 - cannon.1).abs() * 1.001 + 1e-5, reach);
        // The knee goes ahead of the line to the hoof, the hock behind it.
        let ahead = if leg.front { 1.0 } else { -1.0 };
        let cos = (lower.1 * lower.1 + far * far - cannon.1 * cannon.1) / (2.0 * lower.1 * far);
        let bend = if leg.sole {
            0.0
        } else {
            cos.clamp(-1.0, 1.0).acos()
        };
        let one = rest.x.atan2(rest.y) + ahead * bend;
        let knee = along((one, lower.1));
        let down = rest * (far / rest.length().max(1e-6)) - knee;
        let two = down.x.atan2(down.y);
        let whole = base * side;
        let mut at = start;
        for (k, (v, lean)) in chain
            .iter()
            .zip(bones.iter().zip([ease, one - lower.0, two - cannon.0]))
            .take(used)
        {
            let turn = whole * Quat::from_rotation_x(-lean);
            pose[*k] = (turn, at);
            at += turn * *v;
        }
        if leg.sole {
            pose[leg.cannon] = (heel, at);
            at += heel * (b[leg.cannon].tail - b[leg.cannon].head);
        }
        pose[leg.foot] = (hoof, at);
        if self.fallen() > 0.0 {
            self.lies_out(pose, i);
        }
        if !leg.front && self.sit.part > 0.0 {
            self.haunch(pose, leg);
        }
        let sunk = self.rest.ends[usize::from(!leg.front)];
        if sunk > 0.0 {
            self.fold(pose, leg, sunk);
        }
    }

    /// The knees of a frog open to the side, where those of other animals go up and
    /// down: the plane of the leg turns with it, from how it sits to a leg thrown
    /// straight back.
    fn spreads(&self, pose: &mut [Joint], leg: Leg, base: Quat, start: Vec3, to: Vec3, heel: Quat, hoof: Quat) {
        let b = &self.plan.bones;
        let [upper, lower] = [leg.upper, leg.lower].map(|k| b[k].tail - b[k].head);
        let (long, short) = (upper.length(), lower.length());
        let least = (upper + lower).length().min(1.02 * (long - short).abs() + 1e-5);
        let line = to.normalize_or(Vec3::NEG_Y);
        let most = 0.998 * (long + short);
        let far = to.length().clamp(least, most);
        // Which way the knee lies off the line from hip to heel.
        let own = (upper + lower).normalize();
        let sits = (upper - own * upper.dot(own)).normalize();
        let part = if self.hops() && !leg.front { ease((far / most).clamp(0.0, 1.0)) } else { 0.0 };
        let out = Vec3::X * upper.x.signum();
        let way = sits + out * 0.8 * part;
        let way = (way - line * way.dot(line)).normalize_or(out);
        let cos = ((long * long + far * far - short * short) / (2.0 * long * far)).clamp(-1.0, 1.0);
        let knee = (line * cos + way * (1.0 - cos * cos).sqrt()) * long;
        let turn = |was: Vec3, side: Vec3, now: Vec3, by: Vec3| {
            let frame = |a: Vec3, n: Vec3| {
                let a = a.normalize();
                let n = (n - a * n.dot(a)).normalize();
                bevy_math::Mat3::from_cols(a, n, a.cross(n))
            };
            Quat::from_mat3(&(frame(now, by) * frame(was, side).transpose()))
        };
        let (n0, n1) = (own.cross(sits), line.cross(way));
        // In the air they close from straight behind it to how it sits.
        let back = vec3(0.16 * out.x, 0.0, -1.0);
        let shut = |bone: Vec3| Quat::IDENTITY.slerp(turn(bone, n0, back, back.cross(out)), self.trails);
        let turned = [(upper, knee), (lower, line * far - knee)].map(|(bone, now)| base * turn(bone, n0, now, n1).slerp(shut(bone), self.flung));
        pose[leg.upper] = (turned[0], start);
        let at = start + turned[0] * upper;
        pose[leg.lower] = (turned[1], at);
        let at = at + pose[leg.lower].0 * lower;
        pose[leg.cannon] = (heel, at);
        pose[leg.foot] = (hoof, at + heel * (b[leg.cannon].tail - b[leg.cannon].head));
    }

    /// The leg on its way under the body: the front one folds back at the
    /// knee, the hind one lies forward along the belly.
    fn fold(&self, pose: &mut [Joint], leg: Leg, part: f32) {
        let b = &self.plan.bones;
        let h = self.plan.hip;
        let body = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch);
        let out = b[leg.upper].head.x.signum();
        let up =
            |p: Vec3| p.y - (self.at.y - self.pitch.tan() * (body.inverse() * (p - self.at)).z);
        let (round, inside) = self.folds_in(leg.front);
        let body = Quat::from_rotation_y(round) * body;
        // Which way each bone points, across and along the body, and how high
        // its far end lies.
        let lies = if !self.tail.is_empty() {
            crate::croc_body::sprawl(leg.front)
        } else if leg.front && self.plan.paws.is_some() {
            // On its elbows, paws ahead.
            [
                (0.10, -0.62, 0.130),
                (0.06, 1.0, 0.060),
                (0.04, 1.0, 0.040),
                (0.02, 1.0, 0.025),
            ]
        } else if leg.front {
            [
                (0.10, -0.62, 0.150),
                (0.10, 1.0, 0.052),
                (0.16, -1.0, 0.042),
                (0.10, -1.0, 0.022),
            ]
        } else {
            [
                (0.42, 0.80, 0.190),
                (0.10, -1.0, 0.060),
                (0.20, 1.0, 0.040),
                (0.05, 1.0, 0.020),
            ]
        };
        let chain = [leg.upper, leg.lower, leg.cannon, leg.foot];
        // How low the end of each may come: from where it stood to where it lies.
        let mut least = [0.0; 4];
        for (i, &k) in chain.iter().enumerate() {
            let stood = up(pose[k].1 + pose[k].0 * (b[k].tail - b[k].head));
            let lying = 0.9 * lies[i].2 * h;
            least[i] = stood.min(lying) + (lying - stood.min(lying)) * part;
        }
        // How a bone that starts here lies.
        let laid = |i: usize, at: Vec3| {
            let (x, z, high) = lies[i];
            let bone = b[chain[i]].tail - b[chain[i]].head;
            let long = bone.length();
            // As far down as it reaches, without a jolt where it cannot.
            let fall = (high * h - up(at)) / long;
            let fall = 0.97 * fall / (1.0 + fall.powi(8)).powf(0.125);
            let along = vec2(x * out, z).normalize() * (1.0 - fall * fall).sqrt();
            // Bend it as a joint does, about the axis across the body.
            let own = bone.z.atan2(-bone.y);
            let to = along.y.atan2(-fall);
            let bend = Quat::from_rotation_x(own - to);
            let bent = bend * bone / long;
            let turn = Quat::from_rotation_arc(bent, vec3(along.x, fall, along.y)) * bend;
            // One that curls up has its feet inside the ring: forefeet back towards the hind
            // ones, those ahead.
            let own = (x * out).atan2(z);
            let to = if leg.front { [2.90, 1.82, 3.24, 3.60][i] } else { [0.55, 2.65, 0.50, 0.50][i] };
            let round = to * inside.signum() + 0.25 * x * out - own;
            let round = if round.abs() > 4.0 { round - TAU * round.signum() } else { round };
            Quat::from_rotation_y(round * inside.abs()) * turn
        };
        // A turn as three: how far ahead of straight down the bone points, how
        // far out, and how it is twisted. Between two of them it always goes
        // by way of down, as a leg does.
        let split = |i: usize, turn: Quat| {
            let to = turn * (b[chain[i]].tail - b[chain[i]].head).normalize();
            let (ahead, out) = (to.z.atan2(-to.y), to.x.clamp(-1.0, 1.0).asin());
            let way = Quat::from_rotation_x(-ahead) * Quat::from_rotation_z(out);
            (ahead, out, way.inverse() * turn)
        };
        // At first it only bends over the foot it stands on. A front leg with
        // a hoof is down on its knee long before the body is on the ground.
        let (from, to) = match (leg.front, self.plan.paws.is_some()) {
            (true, false) => (0.10, 0.62),
            _ => (0.10, 0.66),
        };
        let by = ease(((part - from) / (to - from)).clamp(0.0, 1.0));
        let mut at = pose[leg.upper].1;
        let start = at;
        let bones = chain.map(|k| b[k].tail - b[k].head);
        let mut turns = [Quat::IDENTITY; 4];
        for i in 0..4 {
            let from = split(i, body.inverse() * pose[chain[i]].0);
            let to = split(i, laid(i, at));
            turns[i] = body
                * Quat::from_rotation_x(-(from.0 + (to.0 - from.0) * by))
                * Quat::from_rotation_z(from.1 + (to.1 - from.1) * by)
                * from.2.slerp(to.2, by);
            at += turns[i] * bones[i];
        }
        // Whatever is below has to fit under the upper bone, so that lifts its
        // far end until nothing goes through the ground.
        let mut need = least[3];
        for i in (1..4).rev() {
            need = (need - (turns[i] * bones[i]).y).max(least[i - 1]);
        }
        let upper = turns[0] * bones[0];
        let lack = need - up(start + upper);
        if lack > 0.0 {
            let side = body * Vec3::X;
            let long = upper.reject_from(side).length();
            let now = (-upper.y / long).clamp(-1.0, 1.0).acos();
            let then = ((-upper.y - lack) / long).clamp(-0.4, 1.0).acos();
            // Elbows go back, and knees ahead.
            let way = if leg.front { 1.0 } else { -1.0 };
            turns[0] = Quat::from_axis_angle(side, way * (then - now)) * turns[0];
        }
        let mut at = start;
        for i in 0..4 {
            pose[chain[i]] = (turns[i], at);
            at += turns[i] * bones[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn herd_walkers_share_contact_geometry_and_keep_independent_gaits() {
        let template = WalkerTemplate::new(Plan::deer(3));
        let at = Vec3::new(1.0, 0.25, 0.0);
        let mut a = template.spawn(at, 0.7);
        let b = template.spawn(-at, -1.3);
        let initial = b.pose().joints;
        let mut reference = Walker::new(template.plan(), at, 0.7);
        let ground = |p: Vec2| 0.25 * p.x + 0.1 * p.y;
        for frame in 0..96 {
            let want = if frame < 30 { Intent::STAND } else { Intent::go(1.3) };
            a.step(1.0 / 60.0, &want, ground);
            reference.step(1.0 / 60.0, &want, ground);
            assert_eq!(a.pose().joints, reference.pose().joints);
            assert_eq!(a.hooves(), reference.hooves());
        }
        assert_eq!(b.pose().joints, initial);
        assert!(template.0.contacts.get().is_none());
        assert_eq!(a.on(Part::Flank, -1.0), reference.on(Part::Flank, -1.0));
        let balls = |w: &Walker| w.trunk_of().bulk.map(|b| (b.at, b.wide, b.of));
        assert_eq!(balls(&a), balls(&reference));
        assert!(std::ptr::eq(a.contacts.get(), b.contacts.get()));
        assert_ne!(balls(&a), balls(&b));
    }

    /// Dragging something heavy, a cat sets off and stops again within a moment.
    #[test]
    fn feet_stay_where_they_are_as_it_stops_and_starts_at_once() {
        for plan in [Plan::puma(3), Plan::deer(3)] {
            let mut w = Walker::new(&plan, Vec3::ZERO, 0.0);
            let dt = 1.0 / 48.0;
            let mut most = 0.0f32;
            for n in 0..2400 {
                let was = w.hooves();
                // Steady for a second, then on and off at every step for a third of one.
                let on = n % 64 < 48 || n % 2 == 0;
                w.speed = if on { 0.6 } else { 0.0 };
                w.step(dt, &if on { Intent::go(0.6) } else { Intent::STAND }, |_| 0.0);
                for (a, b) in was.iter().zip(w.hooves()) {
                    most = most.max(a.distance(b));
                }
            }
            assert!(most < 0.25 * plan.hip, "{}: a foot jumps by {most:.2} m", plan.name);
        }
    }

    /// Nobody we know of has measured the trunk of a big cat; that of a walking
    /// horse moves by some 3 % of its height.
    #[test]
    fn no_trunk_drops_into_its_steps() {
        let horned = Plan::bull(1, crate::Breed::Holstein);
        for plan in [Plan::tiger(1), Plan::lioness(1), Plan::lion(1), Plan::leopard(1), Plan::puma(1), Plan::lynx(1), Plan::bobcat(1), Plan::cow(1), Plan::pig(1), horned] {
            for speed in [0.5, 0.8, 1.2] {
                let mut walker = Walker::new(&plan, Vec3::ZERO, 0.0);
                let mut high = Vec::new();
                for k in 0..960 {
                    walker.step(1.0 / 120.0, &Intent::go(speed), |_| 0.0);
                    if k >= 360 {
                        let joints = walker.pose().joints;
                        high.push(0.5 * (joints[bone::CHEST].1.y + joints[bone::PELVIS].1.y));
                    }
                }
                let (low, top) = high.iter().fold((f32::MAX, f32::MIN), |a, y| (a.0.min(*y), a.1.max(*y)));
                let share = (top - low) / plan.hip;
                assert!(share < 0.035, "{} at {speed} m/s: {:.0} mm up and down", plan.name, (top - low) * 1e3);
            }
        }
    }

    #[test]
    fn gait_direct_register_scapula_plunge_tail_whip_pad_roll_and_double_eased_push() {
        // 1. Direct-register hind-into-front paw placement on cats and foxes during slow walk.
        for plan in [Plan::puma(3), Plan::fox(3)] {
            let h = plan.hip;
            let mut w = Walker::new(&plan, Vec3::ZERO, 0.0);
            let want = Intent::go(0.55 * h.sqrt());
            let mut min_register_err = f32::INFINITY;
            let mut was = w.standing();
            for _ in 0..1600 {
                w.step(0.005, &want, |_| 0.0);
                let now = w.standing();
                if now[2] && !was[2] {
                    if let Some(print) = w.prev_front_toe[0] {
                        let hind = w.feet[2].toe;
                        let err = vec2(hind.x - print.x, hind.z - print.z).length();
                        min_register_err = min_register_err.min(err);
                    }
                }
                was = now;
            }
            assert!(
                min_register_err < 0.25 * h,
                "{}: expected direct-register hind print near forepaw, got {min_register_err} (hip={h})",
                plan.name
            );
        }

        // 2. Un-gated dorsal scapula vertical plunge on walking cats (creep = 0).
        let cat = Plan::puma(3);
        if let Some(blade) = cat.legs[0].blade {
            let mut w = Walker::new(&cat, Vec3::ZERO, 0.0);
            let want = Intent::go(0.7 * cat.hip.sqrt());
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for _ in 0..1000 {
                w.step(0.005, &want, |_| 0.0);
                let pose = w.pose().joints;
                let chest = pose[bone::CHEST];
                let local = chest.0.inverse() * (pose[blade].1 - chest.1);
                min_y = min_y.min(local.y);
                max_y = max_y.max(local.y);
            }
            assert!(
                (max_y - min_y) > 0.005 * cat.hip,
                "expected non-zero scapula vertical plunge during un-crept cat walk: {}",
                max_y - min_y
            );
        }

        // 3. Tail whip counterbalance responds outward on a sharp left turn.
        let mut straight = Walker::new(&cat, Vec3::ZERO, 0.0);
        let mut turning = Walker::new(&cat, Vec3::ZERO, 0.0);
        straight.phase = 0.25;
        turning.phase = 0.25;
        let straight_go = Intent::go(1.8 * cat.hip.sqrt());
        let turn_go = Intent {
            turn: 1.6,
            ..straight_go
        };
        for _ in 0..120 {
            straight.step(0.01, &straight_go, |_| 0.0);
            turning.step(0.01, &turn_go, |_| 0.0);
        }
        let s_pose = straight.pose().joints;
        let t_pose = turning.pose().joints;
        let s_tail_local = s_pose[bone::PELVIS].0.inverse() * s_pose[bone::TAIL].0;
        let t_tail_local = t_pose[bone::PELVIS].0.inverse() * t_pose[bone::TAIL].0;
        assert!(
            s_tail_local.angle_between(t_tail_local) > 0.05,
            "expected tail whip angle shift during sharp turn"
        );
        let tip_axis = cat.bones[bone::TAIL].tail - cat.bones[bone::TAIL].head;
        let s_tip_x = (s_tail_local * tip_axis).x;
        let t_tip_x = (t_tail_local * tip_axis).x;
        assert!(
            t_tip_x < s_tip_x - 0.01 * cat.hip,
            "left turn should whip tail outward right (-X): turn_x={t_tip_x} straight_x={s_tip_x}"
        );

        // 4. Outer paw absorbs more lateral roll compression in a turn.
        let mut left_turn = Walker::new(&cat, Vec3::ZERO, 0.0);
        left_turn.feet[0].air = None;
        left_turn.feet[1].air = None;
        left_turn.feet[0].hold = 0.8;
        left_turn.feet[1].hold = 0.8;
        left_turn.speed = 2.0;
        left_turn.walk(0.05, 1.0, false, false, 2.0, &|_| 0.0);
        assert!(
            left_turn.feet[1].roll < left_turn.feet[0].roll,
            "outer right paw should compress more on left turn: r={} l={}",
            left_turn.feet[1].roll,
            left_turn.feet[0].roll
        );

        // 5. Trunk traveling phase lag yields non-identical pelvis vs chest sway at stride phase.
        let mut cat_w = Walker::new(&cat, Vec3::ZERO, 0.0);
        cat_w.speed = 0.7 * cat.hip;
        cat_w.phase = 0.32;
        let mut pose = vec![(Quat::IDENTITY, Vec3::ZERO); cat_w.plan.bones.len()];
        cat_w.trunk(&mut pose);
        let pelvis_rel = pose[bone::LOIN].0.inverse() * pose[bone::PELVIS].0;
        let chest_rel = pose[bone::LOIN].0.inverse() * pose[bone::CHEST].0;
        assert!(pelvis_rel.angle_between(chest_rel) > 1e-4);

        // 6. Double-eased push starts with zero slope (push[0] lags push[1] smoothly).
        let tiger = Plan::tiger(1);
        let mut tw = Walker::new(&tiger, Vec3::ZERO, 0.0);
        let p0 = tw.push[0];
        tw.step(1.0 / 120.0, &Intent::go(2.5), |_| 0.0);
        let dp1 = tw.push[0] - p0;
        let p1 = tw.push[0];
        tw.step(1.0 / 120.0, &Intent::go(2.5), |_| 0.0);
        let dp2 = tw.push[0] - p1;
        assert!(
            dp1 >= 0.0 && dp2 > dp1 && tw.push[0] < tw.push[1],
            "expected smooth second-order push onset: dp1={dp1} dp2={dp2} p={:?}",
            tw.push
        );
    }
}
