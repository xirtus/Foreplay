//! Photographs of the cast playing soccer, hacky sack and ice hockey, and
//! on roller skates: nothing is posed, they play by themselves until the moment asked for.
//!
//! `sports_stills OUT.ppm SCENE SECONDS W H RAYS DEGREES HEIGHT FIELD EYE BACK CLOTH FRAMES`;
//! scenes are `dribble`, `shot`, `hacky`, `skate`, `race`, `wrist`, `slap`,
//! `shinny`, `goalie` (faces shots one after another), `teams` (a whole game), and on the street `inline`, `quads`, `roller` (hockey) and `tstop`. With 0 rays it prints what happens when; with more than one frame
//! it writes `OUT` with a number for each thirtieth of a second.
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_flora::{grass, grow, species};
use foreplay_motion::ball::{Ball, Goal, Make, Touch};
use foreplay_motion::footbag::Circle;
use foreplay_motion::goalie::{Goalie, Kind};
use foreplay_motion::hockey::{self, Icing, Match, Rink, Shinny, Skater};
use foreplay_motion::ice::{Glider, Gliding, Runners};
use foreplay_motion::soccer::{Footballer, Playing, Want};
use foreplay_people::PoseSpec;
use foreplay_people::attire::Attire;
use foreplay_people::playing::Athlete;
use foreplay_people::tailored::Outfit;
use foreplay_showcase::play::DynDraw;
use foreplay_showcase::mesh::mat;
use foreplay_showcase::play::people::{Clothed, GamePerson};
use foreplay_showcase::play::hockey_kit::{self as kit, Sizes, Team};
use foreplay_showcase::play::sports;
use foreplay_showcase::play::things::rough;
use std::f32::consts::{PI, TAU};

#[path = "common/photo.rs"]
mod photo;
#[path = "common/set.rs"]
mod set;
#[path = "common/wear.rs"]
mod wear;
use photo::{Camera, Scene, Stuff, noise};
use set::*;
use wear::Clothes;

const DT: f32 = 1.0 / 60.0;
/// Seconds that clothes have to fall into the folds of a movement.
const SETTLE: f32 = 1.2;

type Dye = Option<[f32; 3]>;

/// A name, what they wear with its dyes, and their shoes.
type Look = (&'static str, &'static [(&'static str, Dye)], &'static str);

const LAWN: [Look; 4] = [
    ("Mateo", &[("jeans", Some([0.050, 0.085, 0.165])), ("t-shirt", Some([0.34, 0.075, 0.045]))], "court sneakers"),
    ("Imani", &[("cords", Some([0.030, 0.085, 0.075])), ("sweatshirt", Some([0.42, 0.29, 0.05]))], "canvas high tops"),
    ("Kenji", &[("cords", None), ("boxy t-shirt", Some([0.050, 0.105, 0.115]))], "skate shoes"),
    ("Signe", &[("jeans", Some([0.050, 0.085, 0.165])), ("hoodie", None)], "court sneakers"),
];
const FIELD: [Look; 1] = [("Tunde", &[("shorts", Some([0.012, 0.016, 0.035])), ("t-shirt", Some([0.40, 0.030, 0.028]))], "runners")];
const POND: [Look; 4] = [
    ("Mateo", &[("jeans", Some([0.050, 0.085, 0.165])), ("fisherman sweater", Some([0.34, 0.030, 0.028]))], "hockey skates"),
    ("Signe", &[("jeans", Some([0.050, 0.085, 0.165])), ("fisherman sweater", None)], "hockey skates"),
    ("Kenji", &[("cords", None), ("hoodie", Some([0.018, 0.040, 0.075]))], "hockey skates"),
    ("Imani", &[("jeans", Some([0.050, 0.085, 0.165])), ("fisherman sweater", Some([0.030, 0.085, 0.075]))], "hockey skates"),
];

const STREET: [Look; 4] = [
    ("Imani", &[("cords", Some([0.030, 0.085, 0.075])), ("sweatshirt", Some([0.42, 0.29, 0.05]))], "hockey skates"),
    ("Kenji", &[("cords", None), ("boxy t-shirt", Some([0.050, 0.205, 0.215]))], "hockey skates"),
    ("Mateo", &[("cords", Some([0.036, 0.052, 0.120])), ("t-shirt", Some([0.34, 0.075, 0.045]))], "hockey skates"),
    ("Signe", &[("jeans", Some([0.050, 0.085, 0.165])), ("hoodie", None)], "hockey skates"),
];

struct Who {
    one: GamePerson,
    me: Athlete,
    look: Look,
    clothes: Option<Clothes>,
    /// Seen from `base` on the ground: clothes go along with who wears them,
    /// or a fast body would be out of them between two steps.
    pose: PoseSpec,
    base: Vec3,
    /// In a team: which one, their number, and what fits them.
    team: Option<(Team, u8, Sizes)>,
    /// All of them as drawn last, the hair at the end, and the skin.
    worn: Vec<DynDraw>,
    skin: Vec<[f32; 3]>,
}

/// Their kit, hung on them, or as it was hung for the last picture.
fn kitted(one: &GamePerson, text: &str, edge: f32) -> Option<Clothed> {
    let (of, outfit) = (one.fitting(), Outfit::parse(text).ok()?);
    let file = std::env::temp_dir().join(format!("kit-{:016x}.bin", Attire::key(&of.person, &outfit, edge, false)));
    if let Some(a) = std::fs::read(&file).ok().and_then(|b| Attire::from_bytes(&b, &of.person, &outfit)) {
        return of.put_on(a);
    }
    let a = Attire::new(&of.person, &outfit, edge, false, &|| true).ok()??;
    std::fs::write(file, a.to_bytes()).ok()?;
    of.put_on(a)
}

enum Play {
    Soccer { me: Footballer, now: Playing, ball: Ball, goal: Goal, shoots: bool, done: bool },
    Hacky(Circle),
    Ice { me: Skater, now: Icing, puck: Ball, goal: Goal, what: String, done: bool },
    Shinny(Shinny),
    Goalie { me: Box<Goalie>, now: Icing, puck: Ball, was: Vec3, n: u32 },
    Match(Box<Match>),
    Glide { me: Glider, now: Gliding, ball: Ball, stops: bool },
}

impl Play {
    fn new(scene: &str, all: &[Who]) -> Self {
        let build = |k: usize| all[k].me.build().clone();
        match scene {
            "dribble" | "shot" => Self::Soccer {
                me: Footballer::new(build(0), Vec3::ZERO, 0.0, 0.95, 1),
                now: Playing::default(),
                ball: Ball::of(Make::SOCCER, v(0.1, 0.11, 2.0)),
                goal: Goal::small(v(1.0, 0.0, 17.0), PI),
                shoots: scene == "shot",
                done: false,
            },
            "hacky" => Self::Hacky(Circle::new((0..all.len()).map(|k| (build(k), 0.95)).collect(), Vec3::ZERO, 2)),
            "shinny" => {
                let rink = Rink { middle: Vec3::ZERO, half: Vec2::new(8.0, 14.0), corner: 4.0 };
                let goals = vec![Goal::hockey(Vec3::Z * 11.0, PI), Goal::hockey(Vec3::NEG_Z * 11.0, 0.0)];
                let players = (0..all.len()).map(|k| Skater::new(build(k), v(k as f32 * 2.0 - 3.0, 0.0, 0.0), 0.0, 0.8, k as u32)).collect();
                Self::Shinny(Shinny::new(players, Ball::of(Make::PUCK, v(0.0, Make::PUCK_HIGH, 3.0)), goals, rink, 5))
            }
            "goalie" => {
                let goal = Goal::hockey(Vec3::ZERO, 0.0);
                Self::Goalie { me: Box::new(Goalie::new(build(0), goal, 0.9, 3)), now: Icing::default(), puck: Ball::of(Make::PUCK, v(0.0, Make::PUCK_HIGH, 9.0)), was: Vec3::ZERO, n: 0 }
            }
            "teams" => {
                let rink = Rink { middle: Vec3::ZERO, half: Vec2::new(8.0, 14.0), corner: 4.0 };
                let goals = [Goal::hockey(Vec3::NEG_Z * 11.0, 0.0), Goal::hockey(Vec3::Z * 11.0, PI)];
                let one = |k: usize| Skater::new(build(k), v(k as f32 - 3.0, 0.0, 0.0), 0.0, 0.85, k as u32);
                let teams = [(0..3).map(one).collect(), (3..6).map(one).collect()];
                let goalies = [Goalie::new(build(6), goals[0], 0.85, 7), Goalie::new(build(7), goals[1], 0.85, 8)];
                Self::Match(Box::new(Match::new(teams, goalies, Ball::of(Make::PUCK, v(0.0, Make::PUCK_HIGH, 0.0)), goals, rink, 11)))
            }
            "inline" | "quads" | "tstop" => Self::Glide {
                me: Glider::new(build(0), v(0.0, 0.0, -6.0), 0.0).on(if scene == "quads" { Runners::Quads } else { Runners::Inline }),
                now: Gliding::default(),
                ball: Ball::of(Make::PUCK, v(-3.0, Make::PUCK_HIGH, 60.0)),
                stops: scene == "tstop",
            },
            _ => Self::Ice {
                me: Skater::new(build(0), v(0.0, 0.0, -6.0), 0.0, 1.0, 1).on(if scene == "roller" { Runners::Inline } else { Runners::Blades }),
                now: Icing::default(),
                puck: Ball::of(Make::PUCK, v(-0.2, Make::PUCK_HIGH, if scene == "race" { 60.0 } else { -4.2 })),
                goal: Goal::hockey(Vec3::Z * 9.0, PI),
                what: scene.into(),
                done: false,
            },
        }
    }

    /// A line on what happened.
    fn step(&mut self, t: f32) -> String {
        match self {
            Self::Soccer { me, now, ball, goal, shoots, done } => {
                let want = match t {
                    _ if *done => Want::Watch,
                    t if *shoots && t > 1.6 => Want::Shoot(goal.mouth(0.55, 0.62)),
                    _ => Want::Dribble(Quat::from_rotation_y(0.7 * (t * 0.8).sin()) * Vec3::Z * 3.0),
                };
                let touch = me.step(DT, want, ball, true, &[*goal], now);
                *done |= now.kicked;
                format!("at {:.1} ball {:.2} {}{}", me.place().0, ball.at, if now.kicked { "KICK" } else if now.touched.is_some() { "touch" } else { "" }, if touch.contains(Touch::GOAL) { "GOAL" } else { "" })
            }
            Self::Hacky(c) => {
                let was = c.rally;
                c.step(DT);
                format!("bag {:.2} {} {:?} {}", c.bag.at, c.turn, c.players[c.turn].last, if c.rally > was { "KICK" } else { "" })
            }
            Self::Ice { me, now, puck, goal, what, done } => {
                let to = goal.mouth(0.6, 0.6);
                let want = match what.as_str() {
                    _ if *done => hockey::Want::Watch,
                    "race" => hockey::Want::Skate(Vec3::Z * 8.4),
                    _ if !me.has() && !me.busy() => hockey::Want::Take,
                    "skate" => hockey::Want::Carry(Quat::from_rotation_y(1.2 * (t * 0.7).sin()) * Vec3::Z * 4.0),
                    "roller" => hockey::Want::Carry(Quat::from_rotation_y(0.25 * (t * 0.9).sin()) * Vec3::Z * 4.4),
                    _ if t < 1.5 => hockey::Want::Carry(Vec3::Z * 3.4),
                    "slap" => hockey::Want::Slap(to),
                    _ => hockey::Want::Shoot(to),
                };
                let touch = me.step(DT, want, puck, true, &[*goal], now);
                *done |= now.sent;
                format!("at {:.1} puck {:.2} {}{}", me.place().0, puck.at, if now.sent { "SENT" } else if now.touched { "touch" } else { "" }, if touch.contains(Touch::GOAL) { "GOAL" } else { "" })
            }
            Self::Glide { me, now, stops, .. } => {
                let wish = if *stops && t > 4.0 { Vec3::ZERO } else { Quat::from_rotation_y(0.25 * (t * 0.6).sin()) * Vec3::Z * 5.0 };
                me.step(DT, wish, now);
                format!("at {:.1} {:.1} m/s", me.place().0, me.place().2.length())
            }
            Self::Goalie { me, now, puck, was, n } => {
                // A shot every three seconds, from one side and then the other.
                let mut note = "";
                if t >= *n as f32 * 3.0 + 1.0 {
                    let side = if *n % 2 == 0 { 1.0 } else { -1.0 };
                    let from = v(side * 2.5, Make::PUCK_HIGH, 9.0);
                    let to = me.goal.mouth([0.80, 0.25, 0.10, 0.55][*n as usize % 4], [0.70, 0.08, 0.45, 0.05][*n as usize % 4]);
                    let flat = (to - from).with_y(0.0).length();
                    let time = flat / 24.0;
                    if me.has() {
                        me.give(puck, from);
                    }
                    *puck = Ball::of(Make::PUCK, from);
                    puck.velocity = (to - from) / time + Vec3::Y * 0.5 * 9.81 * time;
                    *n += 1;
                    note = "SENT";
                }
                *was = puck.at;
                let touch = puck.step_among(DT, 0.0, &[me.goal]);
                let touch = me.step(DT, *was, puck, touch, now);
                format!("at {:.2} down {:.2} puck {:.2} saves {} {note}{}", me.place().0, me.down(), puck.at, me.saves, if touch.contains(Touch::GOAL) { "GOAL" } else { "" })
            }
            Self::Match(g) => {
                let score = g.score;
                g.step(DT);
                let near = g.players.iter().filter(|p| p.place().0.distance(g.puck.at) < 3.5).count();
                format!("puck {:.1} {near} near {:?} {:?} {}{}", g.puck.at, g.score, g.phase, if g.now.iter().any(|n| n.sent) { "SENT" } else { "" }, if g.score != score { "GOAL" } else { "" })
            }
            Self::Shinny(g) => {
                let touch = g.step(DT);
                format!("puck {:.1} {} {:?} {}{}", g.puck.at, g.turn, g.plan(), if g.now.iter().any(|n| n.sent) { "SENT" } else { "" }, if touch.contains(Touch::GOAL) { "GOAL" } else { "" })
            }
        }
    }

    fn pose(&self, k: usize, me: &mut Athlete) -> PoseSpec {
        match self {
            Self::Soccer { now, .. } => me.pose(&now.body, now.fingers),
            Self::Hacky(c) => me.pose(&c.now[k].body, c.now[k].fingers),
            Self::Ice { now, .. } => me.pose_on_ice(now),
            Self::Shinny(g) => me.pose_on_ice(&g.now[k]),
            Self::Goalie { now, .. } => me.pose_on_ice(now),
            Self::Match(g) => me.pose_on_ice(if k < 6 { &g.now[k] } else { &g.keeps[k - 6] }),
            Self::Glide { now, .. } => me.pose(&now.body, now.fingers),
        }
    }

    fn icing(&self, k: usize) -> Option<(&Icing, usize)> {
        match self {
            Self::Ice { now, me, .. } => Some((now, me.low)),
            Self::Shinny(g) => Some((&g.now[k], g.players[k].low)),
            Self::Goalie { now, .. } => Some((now, 1)),
            Self::Match(g) => Some(if k < 6 { (&g.now[k], g.players[k].low) } else { (&g.keeps[k - 6], 1) }),
            _ => None,
        }
    }

    fn goalie(&self, k: usize) -> Option<&Goalie> {
        match self {
            Self::Goalie { me, .. } => Some(me),
            Self::Match(g) if k >= 6 => Some(&g.goalies[k - 6]),
            _ => None,
        }
    }

    /// What is under somebody's boots, if they skate.
    fn edges(&self, k: usize) -> impl Iterator<Item = foreplay_motion::ice::Edge> {
        match self {
            Self::Glide { now, .. } => now.edges,
            _ => self.icing(k).and_then(|(now, _)| now.edges),
        }
        .into_iter()
        .flatten()
    }

    fn on_wheels(&self) -> bool {
        self.edges(0).any(|e| e.runners.wheels())
    }

    /// Where to look: at one of them, or at the middle of all.
    fn heart(&self, focus: Option<usize>) -> Vec3 {
        match self {
            Self::Soccer { me, .. } => me.place().0,
            Self::Hacky(c) => focus.map_or(c.middle, |k| c.players[k].place().0),
            Self::Ice { me, .. } => me.place().0,
            Self::Glide { me, .. } => me.place().0,
            Self::Goalie { me, .. } => me.place().0,
            Self::Match(g) => focus.map_or(g.puck.at.with_y(0.0), |k| if k < 6 { g.players[k].place().0 } else { g.goalies[k - 6].place().0 }),
            Self::Shinny(g) => focus.map_or(g.puck.at.with_y(0.0), |k| g.players[k].place().0),
        }
    }

    fn goals(&self) -> Vec<Goal> {
        match self {
            Self::Soccer { goal, .. } | Self::Ice { goal, .. } => vec![*goal],
            Self::Shinny(g) => g.goals.clone(),
            Self::Goalie { me, .. } => vec![me.goal],
            Self::Match(g) => g.goals.to_vec(),
            Self::Hacky(_) | Self::Glide { .. } => vec![],
        }
    }

    fn ball(&self) -> &Ball {
        match self {
            Self::Soccer { ball, .. } => ball,
            Self::Hacky(c) => &c.bag,
            Self::Ice { puck, .. } => puck,
            Self::Glide { ball, .. } => ball,
            Self::Shinny(g) => &g.puck,
            Self::Goalie { puck, .. } => puck,
            Self::Match(g) => &g.puck,
        }
    }
}

/// Trees of the forest crate, as they stand round a clearing; `bare` ones have
/// lost their leaves.
fn trees(s: &mut Set, at: &[(Vec3, usize, f32)], bare: bool) {
    let kinds = if bare { [species::SPRUCE, species::BIRCH, species::SPRUCE] } else { [species::MAPLE, species::BIRCH, species::OAK] };
    let grown: Vec<_> = kinds.iter().enumerate().map(|(i, sp)| grow::grow(sp, 31 + i as u64)).collect();
    for (n, (place, kind, size)) in at.iter().enumerate() {
        let (m, sp) = (&grown[kind % 3], &kinds[kind % 3]);
        let turn = Quat::from_rotation_y(n as f32 * 2.4);
        let put = |p: [f32; 3]| *place + turn * Vec3::from(p) * *size;
        let first = m.bark_counts[1] as usize;
        let normal = |o: u32| {
            let f = |x: u32| f32::from(x as u16 as i16) / 32767.0;
            let (x, z) = (f(o), f(o >> 16));
            let y = 1.0 - x.abs() - z.abs();
            let q = if y < 0.0 { v((1.0 - z.abs()) * x.signum(), y, (1.0 - x.abs()) * z.signum()) } else { v(x, y, z) };
            turn * q.normalize_or(Vec3::Y)
        };
        let p: Vec<Vec3> = m.bark.iter().map(|b| put(b.pos)).collect();
        let nn: Vec<Vec3> = m.bark.iter().map(|b| normal(b.normal)).collect();
        let birch = sp.name == "birch";
        let c: Vec<Vec3> = p
            .iter()
            .map(|q| {
                let dark = if birch { rough(*q * v(2.0, 9.0, 2.0)) > 0.22 } else { false };
                let base = Vec3::from(sp.bark) * (0.6 + 0.8 * noise(*q * v(18.0, 4.0, 18.0)));
                if dark { base * 0.25 } else { base }
            })
            .collect();
        s.scene.add(&p, &nn, &c, m.bark_index[..first].chunks_exact(3).map(|t| [t[0], t[1], t[2]]), |_| Stuff::Solid { rough: 0.9, coat: 0.2 });
        if bare && !sp.evergreen {
            continue;
        }
        let (mut lp, mut ln, mut lc, mut lt) = (vec![], vec![], vec![], vec![]);
        for (i, l) in m.leaves.iter().enumerate() {
            let n = normal(l.normal);
            let along = normal(l.axis);
            let side = along.cross(n).normalize_or(Vec3::X);
            let long = l.size * *size;
            let at = put(l.pos);
            let own = noise(at * 7.0 + i as f32 * 0.37);
            let wide = long * sp.leaf_aspect * if sp.evergreen { 0.34 } else { 0.5 };
            let green = Vec3::from(if bare { sp.leaf_summer } else { sp.leaf_autumn.map(|c| c * 0.9) });
            let green = if bare { green } else { green.lerp(sp.leaf_summer.into(), (1.4 * noise(at * 0.5)).min(1.0)) };
            // Snow lies on what looks up.
            let snow = if bare { ((n.y.abs() - 0.35) * 1.3 + rough(at * 1.7) * 0.8).clamp(0.0, 1.0) } else { 0.0 };
            let c = (green * (0.55 + 0.9 * own)).lerp(v(0.74, 0.78, 0.83), snow);
            let b = lp.len() as u32;
            lp.extend([at, at + along * long * 0.45 + side * wide, at + along * long, at + along * long * 0.45 - side * wide]);
            let up = if n.y < 0.0 { -n } else { n };
            ln.extend([up; 4]);
            lc.extend([c; 4]);
            lt.extend([[b, b + 1, b + 2], [b, b + 2, b + 3]]);
        }
        s.scene.add(&lp, &ln, &lc, lt.into_iter(), |_| Stuff::Solid { rough: 0.7, coat: 0.3 });
    }
}

/// How the ground lies: a lawn is never level.
fn lawn(p: Vec3) -> f32 {
    let far = (p.length() - 9.0).max(0.0);
    0.007 * rough(p * 1.1) + 0.012 * (rough(p * 0.31 + 3.0) - 0.1) + 0.020 * far * noise(p * 0.07)
}

/// A worn lawn round `near`: real tufts, thinner where feet have been, with
/// earth between and leaves on it.
fn grass_round(s: &mut Set, near: Vec3, eye: Vec3) {
    let n = 1100usize;
    let all: Vec<(Vec3, Vec3)> = (0..n * n)
        .map(|i| {
            // Closer together where the picture is.
            let f = |k: usize| {
                let u = k as f32 / (n - 1) as f32 * 2.0 - 1.0;
                u * 5.0 + u.powi(5) * 55.0
            };
            let p = v(near.x + f(i % n), 0.0, near.z + f(i / n));
            let soil = v(0.060, 0.042, 0.026) * (0.6 + 0.8 * noise(p * 24.0));
            let moss = v(0.050, 0.085, 0.020) * (0.6 + 0.8 * noise(p * 11.0));
            let c = soil.lerp(moss, (0.45 + 0.5 * rough(p * 0.9) + 0.04 * p.distance(near)).clamp(0.0, 0.92));
            (p + Vec3::Y * (lawn(p) - 0.012 + 0.006 * noise(p * 40.0)), c)
        })
        .collect();
    s.painted(n, n, false, &all, Stuff::Solid { rough: 0.95, coat: 0.15 });
    let tufts: Vec<(grass::GrassMesh, grass::GrassMesh)> = (0..7)
        .map(|k| {
            let shape = grass::GrassShape { count: 0.8, length: 0.30 + 0.05 * (k % 3) as f32, width: 1.25, bend: 0.8, spread: 1.5 };
            let sort = if k % 3 == 0 { grass::GrassSpecies::RedFescue } else { grass::GrassSpecies::KentuckyBluegrass };
            let p = grass::GrassPatch::grow_shaped(sort, 40 + k, shape);
            let pose = grass::GrassPose { wind_mps: v(1.2, 0.0, 0.5), time_s: k as f32, senescence: 0.10 + 0.05 * k as f32, ..Default::default() };
            (p.mesh(grass::GrassLod::Middle, pose), p.mesh(grass::GrassLod::Far, pose))
        })
        .collect();
    let mut dice = 1u32;
    let mut roll = || {
        dice = dice.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        ((dice >> 12) ^ dice) as u16 as f32 / 65535.0
    };
    let look = (near - eye).with_y(0.0).normalize_or(Vec3::Z);
    for i in 0..52_000 {
        // Most of them close by.
        let far = 0.05 + 15.0 * roll().powf(1.25);
        let a = roll() * TAU;
        let p = near + v(a.sin(), 0.0, a.cos()) * far;
        let from = p - eye.with_y(0.0);
        if from.dot(look) < 0.4 || (from.normalize_or(look).dot(look) < 0.80) {
            continue;
        }
        let bald = 0.62 + 0.30 * rough(p * 0.9) + 0.35 * rough(p * 3.7);
        if roll() > bald + 0.05 * far {
            continue;
        }
        let (near_by, far_off) = &tufts[(roll() * 6.99) as usize];
        let m = if from.length() < 5.5 { near_by } else { far_off };
        let turn = Quat::from_rotation_y(roll() * TAU);
        let size = 0.75 + 0.5 * roll();
        let ground = p + Vec3::Y * (lawn(p) - 0.010);
        let at: Vec<Vec3> = m.vertices.iter().map(|q| ground + turn * Vec3::from(q.position) * size).collect();
        let n: Vec<Vec3> = m.vertices.iter().map(|q| turn * Vec3::from(q.normal)).collect();
        let tone = 0.75 + 0.5 * noise(p * 0.8);
        let c: Vec<Vec3> = m.vertices.iter().map(|q| Vec3::from(q.color) * tone).collect();
        s.scene.add(&at, &n, &c, m.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]), |_| Stuff::Solid { rough: 0.55, coat: 0.5 });
    }
    // Leaves that have come down.
    for i in 0..260 {
        let (a, far) = (roll() * TAU, 0.4 + 9.0 * roll().sqrt());
        let p = near + v(a.sin(), 0.0, a.cos()) * far;
        let turn = Quat::from_rotation_y(roll() * TAU) * Quat::from_rotation_x(0.5 * (roll() - 0.5));
        let long = 0.035 + 0.035 * roll();
        let c = [v(0.42, 0.17, 0.03), v(0.35, 0.07, 0.02), v(0.46, 0.30, 0.05), v(0.20, 0.10, 0.04)][i % 4] * (0.7 + 0.5 * roll());
        let ground = p + Vec3::Y * (lawn(p) + 0.030 + 0.02 * roll());
        s.sheet(9, 7, false, c, Stuff::Solid { rough: 0.6, coat: 0.5 }, |r, k| {
            let (u, w) = (r as f32 / 8.0, k as f32 / 6.0 * 2.0 - 1.0);
            let wide = 0.42 * long * (u * PI).sin().max(0.02).powf(0.7) * (1.0 + 0.22 * (u * 21.0).sin());
            ground + turn * v(w * wide, 0.25 * wide * w * w + 0.10 * long * (u * 3.0).sin(), (u - 0.5) * long)
        });
    }
}

/// The bank round a pond: snow shovelled to its edge, higher and lower.
fn bank(p: Vec3, rink: &Rink) -> f32 {
    let out = -rink.inside(p).0;
    let lumps = 0.35 * rough(p * 0.7) + 0.10 * rough(p * 3.1) + 0.025 * rough(p * 13.0);
    let ridge = 0.42 * (-((out - 0.95) / 0.62).powi(2)).exp() * (1.0 + 1.2 * lumps);
    let land = 0.9 * ((out - 1.2) / 14.0).max(0.0).powf(1.15) + 0.35 * lumps * ((out - 0.4) / 2.0).clamp(0.0, 1.0);
    let foot = ((out + 0.10 + 0.20 * lumps) / 0.35).clamp(0.0, 1.0);
    -0.03 + (0.05 + ridge + land + 0.012 * noise(p * 55.0)) * foot * foot * (3.0 - 2.0 * foot)
}

fn pond(s: &mut Set, rink: &Rink, near: Vec3) {
    let inside = |p: Vec3| rink.inside(p).0;
    // Fine where the picture is, coarse further out.
    let half = Vec2::splat(3.2);
    let (lo, hi) = (Vec2::new(near.x, near.z) - half, Vec2::new(near.x, near.z) + half);
    sports::ice(s, lo, hi, 0.004, inside);
    let all = rink.half + 0.6;
    let mid = Vec2::new(rink.middle.x, rink.middle.z);
    let (a, b) = (mid - all, mid + all);
    let e = 0.004;
    for (l, h) in [(a, Vec2::new(b.x, lo.y + e)), (Vec2::new(a.x, hi.y - e), b), (Vec2::new(a.x, lo.y), Vec2::new(lo.x + e, hi.y)), (Vec2::new(hi.x - e, lo.y), Vec2::new(b.x, hi.y))] {
        let (l, h) = (l.max(a), h.min(b));
        if h.x - l.x > 0.05 && h.y - l.y > 0.05 {
            sports::ice(s, l, h, 0.016, inside);
        }
    }
    let n = 1500usize;
    let land: Vec<(Vec3, Vec3)> = (0..n * n)
        .map(|i| {
            let f = |k: usize, half: f32| {
                let u = k as f32 / (n - 1) as f32 * 2.0 - 1.0;
                u * (half + 4.0) + u.powi(9) * 40.0
            };
            let p = v(mid.x + f(i % n, rink.half.x), 0.0, mid.y + f(i / n, rink.half.y));
            let c = v(0.76, 0.80, 0.86) * (0.93 + 0.07 * noise(p * 9.0));
            (p.with_y(bank(p, rink)), c)
        })
        .collect();
    s.painted(n, n, false, &land, Stuff::Solid { rough: 0.95, coat: 0.25 });
    let mut round = vec![];
    for i in 0..58 {
        let a = i as f32 / 58.0 * TAU + 0.05 * rough(v(i as f32, 0.0, 0.0));
        let far = 1.0 + 0.45 * noise(v(i as f32 * 3.3, 1.0, 0.0));
        let p = v(a.sin() * (rink.half.x + 5.0) * far, 0.0, a.cos() * (rink.half.y + 5.0) * far) + rink.middle;
        round.push((p.with_y(bank(p, rink) - 0.05), i, 0.24 + 0.22 * noise(v(i as f32 * 5.1, 4.0, 0.0))));
    }
    trees(s, &round, true);
}

/// A quiet street of [`foreplay_causeway`]'s asphalt along Z between two verges
/// with trees.
fn street(s: &mut Set, near: Vec3) {
    use foreplay_causeway::road::{Build, Road};
    const HALF: f32 = 4.4;
    let road = Road::new(Build::street(7));
    let look = |x: f32, z: f32| {
        let q = road.at(x, z + 16.0);
        let p = v(x, 0.0, z);
        // Stones in the binder, polished where tyres run.
        let stone = noise(p * 210.0);
        let grain = 0.0011 * stone + 0.0006 * noise(p * 520.0);
        let binder = v(0.060, 0.061, 0.064).lerp(v(0.155, 0.150, 0.142), (0.35 + 0.9 * (stone - 0.5) + 0.25 * rough(p * 0.8)).clamp(0.0, 1.0));
        let c = binder.lerp(v(0.23, 0.20, 0.16), (0.7 * q.dust).clamp(0.0, 0.7)) * (1.0 - 0.45 * q.stain.clamp(0.0, 1.0));
        // A worn white line down the middle of the street.
        let paint = (1.0 - ((x - 1.6).abs() - 0.05).max(0.0) * 220.0).clamp(0.0, 1.0) * ((z * 0.25).rem_euclid(1.0) * 40.0 - 14.0).clamp(0.0, 1.0);
        let c = c.lerp(v(0.55, 0.54, 0.50), paint * (0.55 + 0.9 * (noise(p * 60.0) - 0.35)).clamp(0.0, 0.9));
        ((p + Vec3::Y * ((q.h - road.at(near.x, near.z + 16.0).h).clamp(-0.03, 0.03) + grain - 0.0012)), c)
    };
    let part = |s: &mut Set, lo: Vec2, hi: Vec2, step: f32| {
        let (nx, nz) = (((hi.x - lo.x) / step) as usize + 2, ((hi.y - lo.y) / step) as usize + 2);
        let all: Vec<_> = (0..nx * nz).map(|i| look(mix(lo.x, hi.x, (i % nx) as f32 / (nx - 1) as f32), mix(lo.y, hi.y, (i / nx) as f32 / (nz - 1) as f32))).collect();
        s.painted(nz, nx, false, &all, Stuff::Solid { rough: 0.82, coat: 0.25 });
    };
    let (a, b) = (Vec2::new(-HALF, near.z - 2.6), Vec2::new(HALF, near.z + 2.6));
    part(s, a, b, 0.0042);
    part(s, Vec2::new(-HALF, near.z - 40.0), Vec2::new(HALF, a.y + 0.004), 0.03);
    part(s, Vec2::new(-HALF, b.y - 0.004), Vec2::new(HALF, near.z + 40.0), 0.03);
    let mut dice = 7u32;
    let mut roll = || {
        dice = dice.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        ((dice >> 12) ^ dice) as u16 as f32 / 65535.0
    };
    let mesh = [0, 1, 2].map(|k| {
        let shape = grass::GrassShape { count: 0.8, length: 0.34 + 0.05 * k as f32, width: 1.3, bend: 0.8, spread: 1.6 };
        let pose = grass::GrassPose { wind_mps: v(1.2, 0.0, 0.5), time_s: k as f32, senescence: 0.12, ..Default::default() };
        grass::GrassPatch::grow_shaped(grass::GrassSpecies::RedFescue, 60 + k, shape).mesh(grass::GrassLod::Far, pose)
    });
    for side in [1.0f32, -1.0] {
        // The kerb, and the verge behind it.
        let (rows, cols) = (1600, 12);
        let kerb: Vec<_> = (0..rows * cols)
            .map(|i| {
                let (z, u) = (near.z + ((i / cols) as f32 / (rows - 1) as f32 - 0.5) * 80.0, (i % cols) as f32 / (cols - 1) as f32);
                let joint = 1.0 - (1.0 - ((z.rem_euclid(1.0) - 0.5).abs() - 0.494).max(0.0) * 160.0).clamp(0.0, 1.0);
                let (x, y) = (HALF - 0.02 + 0.17 * soft(0.25, 1.0, u), 0.115 * soft(0.0, 0.5, u) - 0.012 * joint);
                let p = v(side * x, y, z);
                (p + Vec3::Y * 0.002 * noise(p * 70.0), v(0.34, 0.33, 0.31) * (0.65 + 0.45 * noise(p * 24.0)) * (1.0 - 0.5 * joint))
            })
            .collect();
        s.painted(rows, cols, false, &kerb, Stuff::Solid { rough: 0.9, coat: 0.15 });
        let n = 420;
        let earth: Vec<_> = (0..n * n)
            .map(|i| {
                let (u, w) = ((i % n) as f32 / (n - 1) as f32, (i / n) as f32 / (n - 1) as f32 * 2.0 - 1.0);
                let p = v(side * (HALF + 0.12 + 30.0 * u * u), 0.0, near.z + w * 40.0);
                (p + Vec3::Y * (0.095 + 0.05 * rough(p * 0.8) * u + 0.8 * u * u), v(0.060, 0.070, 0.024) * (0.6 + 0.8 * noise(p * 12.0)))
            })
            .collect();
        s.painted(n, n, false, &earth, Stuff::Solid { rough: 0.95, coat: 0.1 });
        for i in 0..15_000 {
            let far = 9.0 * roll().powf(1.6);
            let p = v(side * (HALF + 0.19 + far), 0.0, near.z + (roll() * 2.0 - 1.0) * 13.0);
            let u = (far / 30.0).sqrt();
            let ground = p.with_y(0.085 + 0.05 * rough(p * 0.8) * u + 0.8 * u * u);
            let m = &mesh[i % 3];
            let (turn, size) = (Quat::from_rotation_y(roll() * TAU), 0.7 + 0.5 * roll());
            let at: Vec<Vec3> = m.vertices.iter().map(|q| ground + turn * Vec3::from(q.position) * size).collect();
            let normal: Vec<Vec3> = m.vertices.iter().map(|q| turn * Vec3::from(q.normal)).collect();
            let tone = 0.75 + 0.5 * noise(p * 0.8);
            let c: Vec<Vec3> = m.vertices.iter().map(|q| Vec3::from(q.color) * tone).collect();
            s.scene.add(&at, &normal, &c, m.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]), |_| Stuff::Solid { rough: 0.55, coat: 0.5 });
        }
    }
    let round: Vec<_> = (0..26)
        .map(|i| {
            let (side, step) = (if i % 2 == 0 { 1.0 } else { -1.0 }, (i / 2) as f32 - 6.0);
            let x = HALF + 2.6 + 6.5 * noise(v(i as f32 * 2.7, 0.0, 1.0));
            (v(side * x, 0.12, near.z + step * 6.0 + 2.0 * noise(v(i as f32, 3.0, 0.0))), i, 0.42 + 0.22 * noise(v(i as f32 * 1.9, 5.0, 0.0)))
        })
        .collect();
    trees(s, &round, false);
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn soft(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, or: &str| args.get(i).cloned().unwrap_or(or.into());
    let num = |i: usize, or: f32| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(or);
    let scene = arg(2, "shot");
    let t = num(3, 3.0);
    let (w, h, rays) = (num(4, 400.0) as usize, num(5, 500.0) as usize, num(6, 0.0) as u32);
    let frames = num(13, 1.0) as usize;
    let focus: Option<usize> = std::env::var("WHO").ok().and_then(|x| x.parse().ok());
    // Quick looks at a movement do without the forest and the lawn, and
    // without everybody but the one in focus.
    let plain = std::env::var("PLAIN").is_ok();
    let looks: &[Look] = match scene.as_str() {
        "dribble" | "shot" => &FIELD,
        "hacky" => &LAWN,
        "shinny" => &POND,
        "quads" => &STREET[..1],
        "inline" | "tstop" => &STREET[1..2],
        "roller" => &STREET[2..3],
        _ => &POND[..1],
    };
    // Somebody else of them may play alone.
    let alone = std::env::var("AS").ok().and_then(|x| x.parse::<usize>().ok());
    let looks = alone.map_or(looks, |k| if looks[0].2 == "hockey skates" { &POND[k..=k] } else { &LAWN[k..=k] });
    let teams: Vec<(Look, Option<(Team, u8, bool)>)> = match scene.as_str() {
        "teams" => kit::LINES.iter().enumerate().map(|(k, (name, team, number))| ((*name, &[] as &[_], ""), Some((*team, *number, k >= 6)))).collect(),
        "goalie" => kit::LINES[alone.unwrap_or(0) + 6..][..1].iter().map(|(name, team, number)| ((*name, &[] as &[_], ""), Some((*team, *number, true)))).collect(),
        _ => looks.iter().map(|l| (*l, None)).collect(),
    };
    // Under helmets, and eight heads at once have to fit in the memory.
    let hairs = if teams.len() > 4 { 15_000 } else { 60_000 };
    let mut all: Vec<Who> = std::thread::scope(|s| {
        let made: Vec<_> = teams
            .iter()
            .map(|(look, team)| {
                s.spawn(move || {
                    let one = GamePerson::named_in(look.0, hairs, |o| *o = o.base_body()).expect("nobody of that name");
                    let me = Athlete::new(&one.person).expect("joints");
                    let team = team.map(|(t, number, _)| (t, number, Sizes::of(&one)));
                    Who { one, me, look: *look, clothes: None, pose: PoseSpec::default(), base: Vec3::ZERO, team, worn: vec![], skin: vec![] }
                })
            })
            .collect();
        made.into_iter().map(|m| m.join().unwrap()).collect()
    });
    let clock = std::time::Instant::now();
    let mut play = Play::new(&scene, &all);
    let last = t + (frames - 1) as f32 / 30.0;
    let (mut made, mut path) = (0, vec![]);
    let edge = num(12, 0.02);
    for i in 0..=(last / DT).round() as usize {
        let now = i as f32 * DT;
        let note = play.step(now);
        if rays == 0 {
            if i % 12 == 0 || note.contains("SENT") || note.contains("KICK") || note.contains("GOAL") {
                println!("{now:.2} {note}");
            }
            continue;
        }
        if now < t - SETTLE {
            continue;
        }
        std::thread::scope(|s| {
            for (k, who) in all.iter_mut().enumerate() {
                if plain && focus.is_some_and(|f| f != k) {
                    continue;
                }
                let play = &play;
                s.spawn(move || {
                    who.pose = play.pose(k, &mut who.me);
                    who.base = play.heart(Some(k)).with_y(0.0);
                    who.pose.root_translation = (Vec3::from(who.pose.root_translation) - who.base).to_array();
                    if let Some((team, number, sizes)) = &who.team {
                        // As the game dresses them.
                        let goalie = play.goalie(k).is_some();
                        if !who.one.is_clothed() {
                            let c = kitted(&who.one, &team.outfit(*number, goalie), edge).expect("a kit");
                            who.one.change_into(c);
                        }
                        let (at, turn) = who.me.skull();
                        who.one.let_hair_fall(turn);
                        let mut laid = who.one.lay(&who.pose, at - who.base, turn).expect("a pose");
                        who.skin.clone_from(&laid.skin);
                        if goalie {
                            sizes.hide_hand(&mut laid.skin, true);
                        }
                        who.worn = who.one.wears(laid, now, Mat4::IDENTITY);
                        return;
                    }
                    let skin = who.one.person.pose(&who.pose).unwrap();
                    match &mut who.clothes {
                        Some(c) => c.step(&skin, DT),
                        None => who.clothes = Some(Clothes::new(&who.one.person, who.look.1, who.look.2, &who.pose, edge)),
                    }
                });
            }
        });
        path.push(play.heart(focus));
        let due = (t + made as f32 / 30.0) / DT;
        if made < frames && i as f32 >= due.round() {
            // The camera is moved by somebody who does not jerk it.
            let n = path.len().min(40);
            let heart = path[path.len() - n..].iter().sum::<Vec3>() / n as f32;
            let ahead = (path[path.len() - 1] - path[path.len() - n]) * 0.5;
            let look = (heart + ahead).with_y(num(8, 0.95));
            let way = num(7, 150.0).to_radians();
            let out = v(way.sin(), 0.0, way.cos());
            let eye = look + out * num(11, 4.6) + Vec3::Y * num(10, 0.3);
            eprintln!("moved and dressed {:.1?}", clock.elapsed());
            let camera = Camera { eye, target: look, fov: num(9, 0.50), lens: 0.010 };
            let bytes = picture(&play, &mut all, &camera, (w, h, rays), frames == 1, plain);
            eprintln!("drawn {:.1?}", clock.elapsed());
            let mut file = format!("P6\n{w} {h}\n255\n").into_bytes();
            file.extend(bytes);
            let name = arg(1, "/tmp/sports.ppm");
            let name = if frames > 1 { name.replace(".ppm", &format!("_{made:03}.ppm")) } else { name };
            std::fs::write(name, file).unwrap();
            made += 1;
        }
    }
}

fn picture(play: &Play, all: &mut [Who], camera: &Camera, (w, h, rays): (usize, usize, u32), fine: bool, plain: bool) -> Vec<u8> {
    let mut s = Set { scene: Scene::default() };
    let on_wheels = play.on_wheels();
    let on_ice = play.icing(0).is_some() && !on_wheels;
    for (k, who) in all.iter_mut().enumerate() {
        let own = s.scene_len();
        let (at, turn) = who.me.skull();
        let at = at - who.base;
        if let Some((team, _, sizes)) = &who.team {
            let Some(hair) = who.worn.last_mut() else { continue };
            sizes.press_hair(hair, at, turn);
            let first = s.scene_len();
            let (main, second) = (Vec3::from(team.main), Vec3::from(team.second));
            if play.goalie(k).is_some() {
                kit::mask(&mut s, &sizes.head, main, second);
            } else {
                kit::helmet(&mut s, &sizes.head, main, second);
            }
            s.scene.place(first, at + turn * sizes.middle, turn);
            sizes.gloves(&mut s, &who.skin, who.one.person.triangles(), [play.goalie(k).is_none(), true], team);
            let (cloth, body) = who.worn.split_at(who.worn.len() - 3);
            s.person(body);
            for d in cloth {
                let at: Vec<Vec3> = d.mesh.vertices.iter().map(|q| q.pos.into()).collect();
                let n: Vec<Vec3> = d.mesh.vertices.iter().map(|q| q.normal.into()).collect();
                let dye: Vec<Vec3> = d.mesh.vertices.iter().map(|q| Vec3::new(q.color[0], q.color[1], q.color[2]) * (0.90 + 0.20 * noise(Vec3::from(q.pos) * 140.0))).collect();
                let vs = &d.mesh.vertices;
                s.scene.add(&at, &n, &dye, d.mesh.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]), |i| if vs[i as usize].mat == mat::GLOSS_PAINT { Stuff::Solid { rough: 0.35, coat: 1.0 } } else { Stuff::Solid { rough: 0.9, coat: 0.25 } });
            }
        } else {
            let mut skin = who.one.person.pose(&who.pose).unwrap();
            let Some(clothes) = &mut who.clothes else { continue };
            if fine {
                clothes.finer(&skin);
            }
            let worn = clothes.draw(&who.one.person, &who.pose, &mut skin);
            who.one.let_hair_fall(turn);
            s.person(&who.one.draws(&skin, at, turn, Mat4::IDENTITY));
            for c in &worn {
                let n = foreplay_drape::trim::normals(&c.at, &c.tris);
                let dye: Vec<Vec3> = c.at.iter().map(|p| c.colour * (0.90 + 0.20 * noise(*p * 140.0))).collect();
                let look = Stuff::Solid { rough: c.rough, coat: c.coat };
                s.scene.add(&c.at, &n, &dye, c.tris.iter().copied(), |_| look);
            }
        }
        s.scene.place(own, who.base, Quat::IDENTITY);
        if let Some((ice, low)) = play.icing(k) {
            let size = who.me.build().size;
            let (at, turn) = ice.stick.frame();
            let first = s.scene_len();
            match (&who.team, play.goalie(k)) {
                (Some((team, ..)), Some(_)) => kit::stick(&mut s, size, low, team),
                _ => sports::stick(&mut s, size, low),
            }
            s.scene.place(first, at, turn);
        }
        if let (Some(g), Some((team, ..))) = (play.goalie(k), &who.team) {
            let size = who.me.build().size;
            for (i, gear) in g.gear().iter().take(4).enumerate() {
                let first = s.scene_len();
                match gear.kind {
                    Kind::Pad => kit::leg_pad(&mut s, if i == 0 { 1.0 } else { -1.0 }, size, team),
                    Kind::Glove => kit::catcher(&mut s, size, team),
                    _ => kit::blocker(&mut s, size, team),
                }
                s.scene.place(first, gear.at, gear.turn);
            }
        }
        for e in play.edges(k) {
            let size = who.me.build().size;
            let (at, turn) = e.frame(size);
            let first = s.scene_len();
            sports::under(&mut s, size, e.runners, if e.runners == Runners::Quads { v(0.62, 0.16, 0.045) } else { v(0.05, 0.42, 0.44) });
            s.scene.place(first, at, turn);
        }
    }
    let ball = play.ball();
    let first = s.scene_len();
    match play {
        Play::Soccer { .. } => sports::soccer_ball(&mut s, 280),
        Play::Hacky(_) => sports::footbag(&mut s, 160),
        _ => sports::puck(&mut s),
    }
    s.scene.place(first, ball.at, ball.turn);
    for g in play.goals() {
        let first = s.scene_len();
        sports::goal(&mut s, &g, play.icing(0).is_some());
        let (at, turn) = sports::stands(&g);
        s.scene.place(first, at, turn);
    }
    let near = camera.target.with_y(0.0);
    let sun;
    if plain {
        let c = if on_ice { v(0.35, 0.42, 0.46) } else { v(0.10, 0.15, 0.05) };
        s.sheet(120, 120, false, c, Stuff::Solid { rough: 0.8, coat: 0.3 }, |r, k| {
            let p = v(near.x + (k as f32 - 60.0) * 0.2, 0.0, near.z + (r as f32 - 60.0) * 0.2);
            p.with_y(if on_ice { 0.002 * rough(p) - 0.002 } else { lawn(p) - 0.01 })
        });
        s.scene.sky = [v(0.8, 0.85, 0.9), v(0.5, 0.6, 0.8)];
        sun = v(0.4, 0.9, 0.3);
    } else if on_wheels {
        street(&mut s, near);
        s.scene.sky = [v(0.78, 0.74, 0.72), v(0.24, 0.40, 0.72)];
        sun = Quat::from_rotation_y(-0.9) * (camera.eye - camera.target).with_y(0.0).normalize() + Vec3::Y * 0.62;
    } else if on_ice {
        // Whoever races has a pond that is long enough.
        let along = if near.z > 9.0 { near.z - 2.0 } else { 0.0 };
        let rink = match play {
            Play::Shinny(g) => g.rink,
            Play::Match(g) => g.rink,
            _ => Rink { middle: Vec3::Z * along, half: Vec2::new(8.0, 14.0), corner: 4.0 },
        };
        pond(&mut s, &rink, near);
        s.scene.sky = [v(0.80, 0.72, 0.66), v(0.30, 0.44, 0.70)];
        // Low winter sun from the side.
        sun = Quat::from_rotation_y(-0.95) * (camera.eye - camera.target).with_y(0.0).normalize() + Vec3::Y * 0.42;
    } else {
        grass_round(&mut s, near, camera.eye);
        let round: Vec<_> = (0..26)
            .map(|i| {
                let a = i as f32 / 26.0 * TAU;
                let far = 24.0 + 14.0 * noise(v(i as f32 * 3.7, 0.0, 2.0));
                let p = near + v(a.sin(), 0.0, a.cos()) * far;
                (p.with_y(lawn(p) - 0.1), i, 0.40 + 0.30 * noise(v(i as f32 * 1.9, 5.0, 0.0)))
            })
            .collect();
        trees(&mut s, &round, false);
        s.scene.sky = [v(0.66, 0.74, 0.84), v(0.24, 0.40, 0.72)];
        sun = Quat::from_rotation_y(-0.9) * (camera.eye - camera.target).with_y(0.0).normalize() + Vec3::Y * 0.75;
    }
    let light = if on_ice { v(3.6, 2.9, 2.1) } else { v(5.0, 4.2, 3.2) };
    s.scene.sun = Some((sun.normalize(), light, 0.02));
    let clock = std::time::Instant::now();
    s.scene.ready();
    eprintln!("{} triangles sorted {:.1?}", s.scene_len(), clock.elapsed());
    s.scene.photograph(camera, w, h, rays, if on_ice { 0.62 } else { 0.75 })
}
