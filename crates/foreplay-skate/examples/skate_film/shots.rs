// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The film's shots: what is ridden, from where it is seen.

use crate::camera::{Eye, Lens};
use crate::people::Colours;
use crate::world::noise;
use bevy_math::{Vec2, Vec3};
use foreplay_physics::skate_v2::{
    FIXED_DT_120HZ, FootStance, SkateConfig, SkateGrab, SkateRigV2, SkateState, SkateTrick,
};
use foreplay_skate::park::{ObstacleKind, Park, ParkSpec};
use foreplay_skate::pilot::Slide;
use foreplay_skate::{Move, Pilot, Rider, SkaterBody};

pub fn spec() -> ParkSpec {
    ParkSpec {
        seed: 1,
        ..ParkSpec::default()
    }
}

/// The big one, for speed and air.
pub fn big() -> ParkSpec {
    ParkSpec::big(4)
}

pub fn cast() -> Vec<(&'static str, Colours)> {
    vec![
        (
            "Dorian",
            Colours {
                shirt: Vec3::new(0.90, 0.90, 0.88),
                trousers: Vec3::new(0.03, 0.09, 0.62),
                shoes: Vec3::new(0.85, 0.03, 0.25),
            },
        ),
        (
            "Wren",
            Colours {
                shirt: Vec3::new(0.80, 0.02, 0.28),
                trousers: Vec3::new(0.030, 0.028, 0.040),
                shoes: Vec3::new(0.42, 0.80, 0.02),
            },
        ),
    ]
}

/// Where the camera is.
#[derive(Clone, Copy, Debug)]
pub enum View {
    /// Rolls along beside the skater: to the right and behind (`m`), height of
    /// the lens over the ground.
    Beside {
        right: f32,
        behind: f32,
        high: f32,
        lens: Lens,
    },
    /// Stands at a place (over the ground there) and pans.
    From { at: Vec2, high: f32, lens: Lens },
    /// Follows from behind like a game does: distance, height over the skater's
    /// feet, to the side (`m`).
    Chase {
        behind: f32,
        high: f32,
        side: f32,
        lens: Lens,
    },
    /// Through the skater's own eyes, looking down (`rad`) at board and ground.
    Eyes { down: f32, lens: Lens },
    /// Close on the feet, for judging them: rolls along at the toe side.
    Feet,
}

pub struct Shot {
    pub name: &'static str,
    pub who: usize,
    pub start: Vec2,
    pub to: Vec2,
    pub speed: f32,
    pub moves: Vec<Move>,
    /// Part of the ride that is shown (`s`), the end counted from the last move.
    pub from_s: f32,
    pub after_s: f32,
    /// Slow motion: from, to (`s` into the flight of trick number `.2`), factor.
    pub slow: Option<(f32, usize)>,
    pub view: View,
    /// Ridden in the big park.
    pub big: bool,
}

/// A ride, remembered step by step.
pub struct Take {
    riders: Vec<Rider>,
    /// Middle of the skater, smoothed for the camera; and the way they go.
    aim: Vec<Vec3>,
    path: Vec<Vec3>,
    way: Vec<Vec3>,
    /// Behind the skater, slower: where the follow camera swings.
    trail: Vec<Vec3>,
    /// The eyes: place, way they look, up.
    eyes: [Vec<Vec3>; 3],
    /// Film second → ride second, at 240 a second.
    time: Vec<f32>,
    pub view: View,
    park: Park,
    log: Vec<String>,
}

impl Shot {
    /// For looking at one movement, not part of the film.
    pub fn is_study(&self) -> bool {
        self.name == "pad-hit"
    }
}

const STEP: f32 = FIXED_DT_120HZ;

fn smoothstep(x: f32) -> f32 {
    crate::world::step(0.0, 1.0, x)
}

fn blur(v: &[Vec3], seconds: f32) -> Vec<Vec3> {
    let r = (seconds / STEP) as isize;
    (0..v.len() as isize)
        .map(|i| {
            let (mut s, mut all) = (Vec3::ZERO, 0.0);
            for k in (-2 * r..=2 * r).step_by(3) {
                let w = (-0.5 * (k as f32 / r as f32).powi(2)).exp();
                s += v[(i + k).clamp(0, v.len() as isize - 1) as usize] * w;
                all += w;
            }
            s / all
        })
        .collect()
}

/// How far that line turns off the park's own (`rad`).
const PAST_PAD: f32 = -0.24;

impl Take {
    pub fn new(park: &Park, shot: &Shot, scale: f32) -> Self {
        let env = park.environment();
        let mut rig = SkateRigV2::new(park.on(shot.start), FootStance::Regular);
        rig.config = SkateConfig {
            rolling_drag: 0.045,
            min_pop_velocity: 2.7,
            max_pop_velocity: 4.0,
            rail_snap_radius: 0.26,
            push_accel: 6.2,
            pump_gain: 1.0,
            ..SkateConfig::default()
        };
        let d = (shot.to - shot.start).normalize();
        rig.forward = Vec3::new(d.x, 0.0, d.y);
        rig.rider_vel = rig.forward * shot.speed;
        let mut pilot = Pilot::new(shot.moves.clone());
        let shape = park.shape.clone();
        let mut rider =
            Rider::new(&rig, scale, false).on_floor(move |p| shape.height(Vec2::new(p.x, p.z)));
        let (mut riders, mut mid, mut flights, mut log) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut end = None;
        for i in 0..(40.0 / STEP) as usize {
            let t = i as f32 * STEP;
            let was = rig.state;
            let input = pilot.step(&rig, STEP);
            let e = rig.step_120hz(&input, &env);
            rider.follow(&rig, &input, STEP);
            if rig.state == SkateState::Airborne && was != SkateState::Airborne {
                flights.push(t);
                log.push(format!(
                    "{t:.2} up {:?} at {:.1} m/s",
                    rig.active_trick,
                    rig.rider_vel.length()
                ));
            }
            if let Some(k) = e.landed_trick {
                log.push(format!(
                    "{t:.2} did {k:?}, {:.1} m/s, peak {:.2}, turned {:.0}°",
                    rig.rider_vel.length(),
                    rig.air_peak_y,
                    0.0
                ));
            }
            if rig.state == SkateState::Bailed {
                if was != SkateState::Bailed {
                    log.push(format!("{t:.2} FELL {:?}", rig.last_bail.map(|b| b.reason)));
                }
                end = end.or(Some(t));
            }
            let miss = rider.reach_error();
            if miss > 0.03 && i % 6 == 0 {
                log.push(format!("{t:.2} foot {miss:.2} m off"));
            }
            if std::env::var("TRACE").is_ok() && i % 12 == 0 {
                log.push(format!(
                    "{t:.1} {:?} move {} at {:.2} speed {:.2} push {:.2} up {:.2}",
                    rig.state,
                    pilot.now,
                    rig.board.position,
                    rig.speed_along(),
                    rig.push_phase,
                    rig.up.y
                ));
            }
            riders.push(rider.clone());
            // Who falls is followed, not the board.
            mid.push(
                rider
                    .runout()
                    .map_or(rig.board.position + rig.up * 0.62, |r| {
                        r.hips() - Vec3::Y * 0.25
                    }),
            );
            if pilot.done() {
                end = end.or(Some(t));
            }
            if end.is_some_and(|e| t > e + shot.after_s.max(0.05)) {
                break;
            }
        }
        let last = riders.len() as f32 * STEP - STEP;
        let mut time = Vec::new();
        let mut t = shot.from_s;
        while t < last {
            time.push(t);
            let slow = shot.slow.map_or(1.0, |(k, n)| {
                let from = flights.get(n).copied().unwrap_or(f32::INFINITY);
                let inside = crate::world::step(from - 0.10, from + 0.02, t)
                    * (1.0 - crate::world::step(from + 0.75, from + 1.0, t));
                1.0 + (k - 1.0) * inside
            });
            t += slow / 240.0;
        }
        let path = blur(&mid, 0.30);
        let mut way: Vec<Vec3> = (0..path.len())
            .map(|i| path[(i + 1).min(path.len() - 1)] - path[i.saturating_sub(1)])
            .collect();
        // Somebody who has stopped is still seen from the same side.
        for i in 1..way.len() {
            if Vec2::new(way[i].x, way[i].z).length() < 1.6 * 2.0 * STEP {
                way[i] = way[i - 1];
            }
        }
        let way = blur(
            &way.iter()
                .map(|w| Vec3::new(w.x, 0.0, w.z).normalize_or_zero())
                .collect::<Vec<_>>(),
            0.35,
        );
        let head = foreplay_motion::own::skeleton()
            .names
            .iter()
            .position(|n| n == "Head")
            .expect("a head");
        let mut eyes = [Vec::new(), Vec::new(), Vec::new()];
        if matches!(shot.view, View::Eyes { .. }) {
            for (r, w) in riders.iter().zip(&way) {
                let g = r.pose();
                let (at, turn) = (g.pos[head], g.rot[head]);
                let up = turn * Vec3::Y;
                eyes[0].push(at + (up * 0.12 + turn * Vec3::Z * 0.21) * scale);
                // Where the face points, pulled towards where it goes.
                eyes[1].push((turn * Vec3::Z * 0.86 + *w * 0.14).normalize_or(*w));
                eyes[2].push((up + Vec3::Y * 0.6).normalize_or(Vec3::Y));
            }
            // A strap on the head swallows the shakes.
            eyes = [
                blur(&eyes[0], 0.025),
                blur(&eyes[1], 0.10),
                blur(&eyes[2], 0.10),
            ];
        }
        let trail = blur(&way, 0.45);
        Self {
            trail,
            eyes,
            aim: blur(&mid, 0.085),
            path,
            way,
            riders,
            time,
            view: shot.view,
            park: park.clone(),
            log,
        }
    }

    /// Nobody may, not even after the last trick.
    pub fn fell(&self) -> bool {
        self.log.iter().any(|l| l.contains("FELL"))
    }

    pub fn report(&self, shot: &Shot) -> String {
        format!(
            "{} ({:.1} s)\n  {}",
            shot.name,
            self.seconds(),
            self.log.join("\n  ")
        )
    }

    /// The hardest jerks of the body: joints whose speed changes most in a
    /// sixtieth of a second, for finding what does not flow.
    pub fn jerks(&self, body: &mut SkaterBody) -> String {
        // The furthest either ankle is bent: which way, how far, when.
        let mut worst = [(0.0f32, 0.0f32, 0usize); 4];
        for (i, r) in self.riders.iter().enumerate().skip(2) {
            body.bones(r);
            for (foot, a) in body.ankles().into_iter().enumerate() {
                assert!(
                    a.is_human(),
                    "an ankle breaks at {:.2} s: {a:?}",
                    i as f32 * STEP
                );
                for (w, v) in worst
                    .iter_mut()
                    .zip([a.up, -a.up, a.roll.abs(), a.twist.abs()])
                {
                    if v > w.0 {
                        *w = (v, i as f32 * STEP, foot);
                    }
                }
            }
        }
        let bends: String = ["up", "down", "roll", "twist"]
            .iter()
            .zip(worst)
            .map(|(n, (v, t, foot))| format!("  {n} {:.0}° at {t:.2} foot {foot}", v.to_degrees()))
            .collect();
        let poses: Vec<Vec<Vec3>> = self
            .riders
            .iter()
            .step_by(2)
            .map(|r| r.pose().pos)
            .collect();
        let mut all: Vec<(f32, usize, usize)> = Vec::new();
        for (i, w) in poses.windows(3).enumerate() {
            for j in 0..w[0].len() {
                all.push((
                    ((w[2][j] - w[1][j]) - (w[1][j] - w[0][j])).length() * 3600.0,
                    i,
                    j,
                ));
            }
        }
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        let names = foreplay_motion::own::skeleton().names;
        let mut seen: Vec<usize> = Vec::new();
        let mut out = format!("  ankles{bends}\n");
        for (a, i, j) in all {
            if seen.iter().all(|k| k.abs_diff(i) > 6) {
                seen.push(i);
                out += &format!(
                    "  jerk {:.2} s {} {a:.0} m/s2\n",
                    (i + 1) as f32 / 60.0,
                    names[j]
                );
                if seen.len() == 7 {
                    break;
                }
            }
        }
        out
    }

    /// Length on film.
    pub fn seconds(&self) -> f32 {
        self.time.len() as f32 / 240.0
    }

    /// Everything `k` times slower.
    pub fn slow(&mut self, k: f32) {
        let n = (self.time.len() as f32 * k) as usize;
        self.time = (0..n).map(|i| self.at(i as f32 / 240.0 / k)).collect();
    }

    /// Ride second at a film second.
    pub fn at(&self, film: f32) -> f32 {
        let i = (film * 240.0).clamp(0.0, self.time.len() as f32 - 1.0);
        let (a, b) = (
            self.time[i as usize],
            self.time[(i as usize + 1).min(self.time.len() - 1)],
        );
        a + (b - a) * i.fract()
    }

    /// The skater at a ride second, between two steps of the rig.
    pub fn rider(&self, t: f32) -> Rider {
        let i = (t / STEP).clamp(0.0, self.riders.len() as f32 - 1.0);
        let (a, b) = (
            &self.riders[i as usize],
            &self.riders[(i as usize + 1).min(self.riders.len() - 1)],
        );
        a.between(b, i.fract())
    }

    pub fn eye(&self, film: f32) -> Eye {
        let i = (self.at(film) / STEP).clamp(0.0, self.riders.len() as f32 - 1.001);
        let get = |v: &[Vec3]| v[i as usize].lerp(v[(i as usize + 1).min(v.len() - 1)], i.fract());
        let (aim, path, way) = (
            get(&self.aim),
            get(&self.path),
            get(&self.way).normalize_or(Vec3::X),
        );
        // Somebody holds it.
        let shake = |k: f32, hz: f32| {
            noise(Vec3::new(film * hz, k * 9.1, 0.5)) - 0.5
                + 0.35 * (noise(Vec3::new(film * hz * 3.1, k * 5.7, 7.5)) - 0.5)
        };
        match self.view {
            View::Feet => {
                let feet = |k: f32| {
                    let r = self.rider((i + k) * STEP);
                    // Off the board it stays with the skater.
                    r.runout().map_or(r.board().0, |run| {
                        run.hips() - Vec3::Y * (0.72 * smoothstep(run.seconds() / 0.3))
                            - Vec3::Y * (0.50 * (1.0 - smoothstep(run.seconds() / 0.3)))
                    })
                };
                // Steady over a tenth of a second, so the feet move, not the picture.
                let to = (-12..=12).map(|k| feet(k as f32)).sum::<Vec3>() / 25.0;
                let at = to + way.cross(Vec3::Y) * 2.2 + way * 0.7;
                let floor = self.park.shape.height(Vec2::new(at.x, at.z));
                let at = at.with_y((to.y + 0.35).max(floor + 0.25));
                Eye::new(at, to + Vec3::Y * 0.22, 0.0, Lens::Long(27.0))
            }
            View::Eyes { down, lens } => {
                let (at, look, up) = (
                    get(&self.eyes[0]),
                    get(&self.eyes[1]).normalize_or(way),
                    get(&self.eyes[2]).normalize_or(Vec3::Y),
                );
                let up = (up - look * up.dot(look)).normalize_or(Vec3::Y);
                let look = look * down.cos() - up * down.sin();
                Eye {
                    clear: 0.40,
                    ..Eye::tilted(at, at + look, up, 0.03 * shake(7.0, 2.4), lens)
                }
            }
            View::Chase {
                behind,
                high,
                side,
                lens,
            } => {
                let back = get(&self.trail).normalize_or(way);
                let p = path - back * behind + back.cross(Vec3::Y) * side;
                let floor = self.park.shape.height(Vec2::new(p.x, p.z));
                let y = (path.y - 0.62 + high).max(floor + 0.30);
                let at = Vec3::new(p.x, y, p.z)
                    + Vec3::new(shake(1.0, 1.3), shake(2.0, 1.7), shake(3.0, 1.3)) * 0.05;
                let to = aim + way * 0.7 + Vec3::Y * 0.10;
                Eye::new(at, to, 0.03 * shake(7.0, 1.0), lens)
            }
            View::Beside {
                right,
                behind,
                high,
                lens,
            } => {
                let side = way.cross(Vec3::Y);
                let p = path + side * right - way * behind;
                let floor = self.park.shape.height(Vec2::new(p.x, p.z));
                let at = Vec3::new(p.x, floor + high, p.z)
                    + Vec3::new(shake(1.0, 2.6), shake(2.0, 3.4), shake(3.0, 2.6)) * 0.07;
                Eye::new(
                    at,
                    aim - Vec3::Y * 0.02
                        + Vec3::new(shake(4.0, 2.2), shake(5.0, 2.8), shake(6.0, 2.2)) * 0.08,
                    0.10 * shake(7.0, 1.6),
                    lens,
                )
            }
            View::From { at, high, lens } => {
                let floor = self.park.shape.height(at);
                let at = Vec3::new(at.x, floor + high, at.y)
                    + Vec3::new(shake(1.0, 1.1), shake(2.0, 1.4), shake(3.0, 1.1)) * 0.025;
                let d = at.distance(aim);
                Eye::new(
                    at,
                    aim + Vec3::Y * 0.10
                        + Vec3::new(shake(4.0, 1.3), shake(5.0, 1.7), shake(6.0, 1.3)) * 0.012 * d,
                    0.02 * shake(7.0, 0.9),
                    lens,
                )
            }
        }
    }
}

/// The film, in order.
pub fn all(parks: &[Park; 2]) -> Vec<Shot> {
    let [park, large] = parks;
    let (box_, ledge, rail, pad) = (
        park.obstacle(ObstacleKind::Funbox).expect("default park has funbox"),
        park.obstacle(ObstacleKind::Ledge).expect("default park has ledge"),
        park.obstacle(ObstacleKind::Rail).expect("default park has rail"),
        park.obstacle(ObstacleKind::ManualPad).expect("default park has manual pad"),
    );
    let bowl = park.shape.circles[0];
    let gap = large.obstacle(ObstacleKind::Gap).expect("big park has gap");
    let deep = large.shape.circles[0];
    let v = Vec2::new;
    let foot = box_.half.x + box_.bank;
    // Down the park, and across it to the right.
    let (a, side) = (rail.along(), v(-rail.along().y, rail.along().x));
    // Over the middle of the funbox and past the manual pad behind it.
    let past_pad = Vec2::from_angle(PAST_PAD).rotate(a);
    // The gap is jumped away from the deep bowl.
    let over = gap.along();
    let lip = gap.half.x;
    let across = v(-over.y, over.x);
    vec![
        // A line: kickflip off the funbox, manual over the pad, out with a shove-it.
        Shot {
            name: "line",
            who: 0,
            start: box_.at - a * (foot + 6.0),
            to: box_.at,
            speed: 5.4,
            moves: vec![
                Move::Ride {
                    to: box_.at - a * (foot + 1.0),
                    speed: 7.0,
                },
                Move::Pop {
                    at: box_.at + a * (box_.half.x - 0.35),
                    trick: SkateTrick::Kickflip,
                    power: 0.35,
                    spin: 0.0,
                },
                Move::Pop {
                    at: pad.at - a * (pad.half.x + 0.75),
                    trick: SkateTrick::Ollie,
                    power: 0.08,
                    spin: 0.0,
                },
                Move::Manual {
                    to: pad.at + a * (pad.half.x - 1.25),
                },
                Move::Pop {
                    at: pad.at + a * (pad.half.x - 0.12),
                    trick: SkateTrick::Kickflip,
                    power: 0.25,
                    spin: 0.0,
                },
            ],
            from_s: 0.0,
            after_s: 0.9,
            slow: None,
            view: View::Beside {
                right: 1.12,
                behind: 0.35,
                high: 0.30,
                lens: Lens::Fisheye(50.0),
            },
            big: false,
        },
        // The rail, across it.
        Shot {
            name: "boardslide",
            who: 1,
            start: rail.at + a * 8.0 + side * 0.9,
            to: rail.at,
            speed: 3.4,
            moves: vec![
                Move::Ride {
                    to: rail.at + a * 4.2 + side * 0.34,
                    speed: 5.4,
                },
                Move::Grind {
                    at: rail.at + a * (rail.half.x + 1.15) + side * 0.22,
                    slide: Slide::Boardslide,
                    power: 0.15,
                    out: None,
                },
            ],
            from_s: 0.45,
            after_s: 0.8,
            slow: None,
            view: View::From {
                at: rail.at - a * 3.4 - side * 3.1,
                high: 0.55,
                lens: Lens::Long(33.0),
            },
            big: false,
        },
        // Up the deep wall and out.
        Shot {
            name: "indy",
            who: 0,
            start: bowl.0 + v(bowl.1 * 0.45, 0.0),
            to: bowl.0,
            speed: 7.7,
            moves: vec![Move::Air {
                over: bowl.0 - v(bowl.1 + 1.0, 0.0),
                grab: Some(SkateGrab::Indy),
                spin: 0.6,
            }],
            from_s: 0.7,
            after_s: 0.7,
            slow: None,
            view: View::From {
                at: bowl.0 + v(-bowl.1 - 0.6, -2.6),
                high: 0.5,
                lens: Lens::Long(50.0),
            },
            big: false,
        },
        // Along the ledge on both trucks, out with a shove-it.
        Shot {
            name: "ledge",
            who: 1,
            start: ledge.at + a * 8.4 - side * 0.9,
            to: ledge.at,
            speed: 3.8,
            moves: vec![
                Move::Ride {
                    to: ledge.at + a * 4.6 - side * (ledge.half.y + 0.40),
                    speed: 5.6,
                },
                Move::Grind {
                    at: ledge.at + a * (ledge.half.x + 1.0) - side * (ledge.half.y + 0.24),
                    slide: Slide::FiveO,
                    power: 0.15,
                    out: Some((SkateTrick::PopShuvit, 0.0, 0.90)),
                },
            ],
            from_s: 0.4,
            after_s: 0.8,
            slow: None,
            view: View::Beside {
                right: 1.15,
                behind: 0.45,
                high: 0.30,
                lens: Lens::Fisheye(50.0),
            },
            big: false,
        },
        // The big flip off the funbox, slowed down.
        Shot {
            name: "treflip",
            who: 0,
            start: box_.at - past_pad * (foot + 6.0),
            to: box_.at,
            speed: 5.8,
            moves: vec![
                Move::Ride {
                    to: box_.at - past_pad * (foot + 1.0),
                    speed: 7.2,
                },
                Move::Pop {
                    at: box_.at + past_pad * (box_.half.x - 0.35),
                    trick: SkateTrick::Treflip,
                    power: 0.6,
                    spin: 0.0,
                },
            ],
            from_s: 1.0,
            after_s: 0.8,
            slow: Some((0.25, 0)),
            view: View::From {
                at: box_.at + a * (foot + 1.2) + side * 2.1,
                high: 0.28,
                lens: Lens::Long(44.0),
            },
            big: false,
        },
        // One and a half turns over the deep end.
        Shot {
            name: "five-forty",
            who: 1,
            start: bowl.0 + v(bowl.1 * 0.45, 0.4),
            to: bowl.0,
            speed: 9.4,
            moves: vec![Move::Air {
                over: bowl.0 - v(bowl.1 + 1.0, 0.0),
                grab: Some(SkateGrab::Mute),
                spin: -1.0,
            }],
            from_s: 0.35,
            after_s: 0.7,
            slow: Some((0.35, 0)),
            view: View::From {
                at: bowl.0 + v(-bowl.1 - 0.2, 1.9),
                high: 0.75,
                lens: Lens::Fisheye(36.0),
            },
            big: false,
        },
        // Round the deep end high on the wall, then stop across the way.
        Shot {
            name: "carve",
            who: 0,
            start: bowl.0 + v(bowl.1 * 0.5, -bowl.1 * 0.62),
            to: bowl.0 + v(-bowl.1 * 0.4, -bowl.1 * 0.8),
            speed: 7.4,
            moves: vec![
                Move::Ride {
                    to: bowl.0 + v(-bowl.1 * 0.62, -bowl.1 * 0.64),
                    speed: 0.0,
                },
                Move::Ride {
                    to: bowl.0 + v(-bowl.1 * 0.90, 0.0),
                    speed: 0.0,
                },
                Move::Ride {
                    to: bowl.0 + v(-bowl.1 * 0.50, bowl.1 * 0.70),
                    speed: 0.0,
                },
                Move::Ride {
                    to: bowl.0 + v(bowl.1 * 0.5, bowl.1 * 0.30),
                    speed: 0.0,
                },
            ],
            from_s: 0.5,
            after_s: 0.5,
            slow: None,
            view: View::Beside {
                right: -1.7,
                behind: 0.7,
                high: 0.6,
                lens: Lens::Fisheye(52.0),
            },
            big: false,
        },
        // Down the wall, up the other one and out, through their own eyes.
        Shot {
            name: "eyes",
            who: 0,
            start: bowl.0 + v(bowl.1 * 0.9, 0.6),
            to: bowl.0,
            speed: 8.2,
            moves: vec![Move::Air {
                over: bowl.0 - v(bowl.1 + 1.0, 0.0),
                grab: Some(SkateGrab::Indy),
                spin: 0.6,
            }],
            from_s: 0.0,
            after_s: 1.4,
            slow: None,
            view: View::Eyes {
                down: 0.60,
                lens: Lens::Fisheye(50.0),
            },
            big: false,
        },
        // Through the street part, followed like in a game.
        Shot {
            name: "street",
            who: 1,
            start: box_.at - a * (foot + 7.5),
            to: box_.at,
            speed: 6.2,
            moves: vec![
                Move::Ride {
                    to: box_.at - a * (foot + 1.0),
                    speed: 8.2,
                },
                Move::Pop {
                    at: box_.at + a * (box_.half.x - 0.35),
                    trick: SkateTrick::Heelflip,
                    power: 0.45,
                    spin: 0.0,
                },
                Move::Pop {
                    at: pad.at - a * (pad.half.x + 0.80),
                    trick: SkateTrick::Ollie,
                    power: 0.08,
                    spin: 0.0,
                },
                Move::Pop {
                    at: pad.at + a * (pad.half.x - 0.12),
                    trick: SkateTrick::PopShuvit,
                    power: 0.25,
                    spin: 0.0,
                },
            ],
            from_s: 0.0,
            after_s: 0.4,
            slow: None,
            view: View::Chase {
                behind: 2.7,
                high: 1.15,
                side: 0.35,
                lens: Lens::Long(58.0),
            },
            big: false,
        },
        // The gap from far away: speed, a whole turn, down the other side.
        Shot {
            name: "gap",
            who: 1,
            start: gap.at - over * (lip + gap.bank + 11.0),
            to: gap.at,
            speed: 12.2,
            moves: vec![
                Move::Ride {
                    to: gap.at - over * (lip + gap.bank + 1.0),
                    speed: 12.0,
                },
                Move::Air {
                    over: gap.at + over * 14.0,
                    grab: Some(SkateGrab::Melon),
                    spin: -1.0,
                },
            ],
            from_s: 0.0,
            after_s: 0.9,
            slow: None,
            view: View::From {
                at: gap.at - across * 9.0 + over * 1.5,
                high: 0.9,
                lens: Lens::Long(35.0),
            },
            big: true,
        },
        // The same way again, from the skater's head.
        Shot {
            name: "gap-eyes",
            who: 0,
            start: gap.at - over * (lip + gap.bank + 13.0),
            to: gap.at,
            speed: 12.2,
            moves: vec![
                Move::Ride {
                    to: gap.at - over * (lip + gap.bank + 1.0),
                    speed: 12.0,
                },
                Move::Air {
                    over: gap.at + over * 14.0,
                    grab: Some(SkateGrab::Indy),
                    spin: 0.0,
                },
            ],
            from_s: 0.0,
            after_s: 0.85,
            slow: None,
            view: View::Eyes {
                down: 0.55,
                lens: Lens::Fisheye(50.0),
            },
            big: true,
        },
        // As high as it goes, a whole turn, seen from the floor of the bowl.
        Shot {
            name: "sky",
            who: 0,
            start: deep.0 + v(deep.1 * 0.8, 0.4),
            to: deep.0,
            speed: 12.6,
            moves: vec![Move::Air {
                over: deep.0 - v(deep.1 + 1.0, 0.0),
                grab: Some(SkateGrab::Mute),
                spin: 1.0,
            }],
            from_s: 0.55,
            after_s: 1.3,
            slow: Some((0.55, 0)),
            view: View::From {
                at: deep.0 - v(deep.1 - 8.5, 3.4),
                high: 0.45,
                lens: Lens::Long(36.0),
            },
            big: true,
        },
        // Lands the flip and hits the pad: the board stops, the skater runs it out.
        Shot {
            name: "pad-hit",
            who: 0,
            start: box_.at - a * (foot + 6.0),
            to: box_.at,
            speed: 5.8,
            moves: vec![
                Move::Ride {
                    to: box_.at - a * (foot + 1.0),
                    speed: 7.2,
                },
                Move::Pop {
                    at: box_.at + a * (box_.half.x - 0.35),
                    trick: SkateTrick::Treflip,
                    power: 0.6,
                    spin: 0.0,
                },
                Move::Ride {
                    to: pad.at + a * 6.0,
                    speed: 4.0,
                },
            ],
            from_s: 2.35,
            after_s: 1.7,
            slow: None,
            view: View::From {
                at: pad.at - a * (pad.half.x - 0.7) + side * 4.2,
                high: 0.85,
                lens: Lens::Long(23.0),
            },
            big: false,
        },
    ]
}
