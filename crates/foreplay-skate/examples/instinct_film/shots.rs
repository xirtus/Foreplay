// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The shots: who does what, and where the camera is.

use crate::camera::{Eye, Lens};
use crate::moves::{Act, Fight, Going, Meeting, Shown, Way, sword};
use crate::people::{Colours, Drawn, Skater};
use crate::world::{Mark, noise, step};
use bevy_math::{Quat, Vec3};
use foreplay_motion::combat::{Arms, Blow};
use foreplay_motion::control::Wish;
use foreplay_motion::database::Database;
use foreplay_motion::duo::Kind;
use foreplay_motion::own::{self, Style};
use std::f32::consts::FRAC_PI_2;
use std::sync::Arc;

pub const ALL: [&str; 15] = ["title", "end", "versus", "walk", "loops", "instinct", "run", "great", "blade", "fists", "hug", "shake", "argue", "wave", "crowd"];

pub struct Take {
    pub people: Vec<Skater>,
    /// Things held, and by whom.
    pub things: Vec<(usize, Drawn)>,
    acts: Vec<Box<dyn Act>>,
    pub seconds: f32,
    /// Seconds of film to seconds of the act.
    speed: Vec<(f32, f32)>,
    pub eye: Box<dyn Fn(f32) -> Eye>,
    pub marks: Vec<Mark>,
    pub report: String,
    /// Who wears a band across the chest.
    pub bands: Vec<bool>,
}

fn colours(who: &str) -> Colours {
    let c = |shirt: [f32; 3], trousers: [f32; 3], shoes: [f32; 3]| Colours { shirt: shirt.into(), trousers: trousers.into(), shoes: shoes.into() };
    match who {
        "Wren" => c([0.80, 0.02, 0.28], [0.030, 0.028, 0.040], [0.42, 0.80, 0.02]),
        "Alma" => c([0.02, 0.45, 0.50], [0.05, 0.05, 0.13], [0.90, 0.36, 0.03]),
        "Ellis" => c([0.92, 0.46, 0.02], [0.06, 0.06, 0.07], [0.80, 0.80, 0.78]),
        "Kofi" => c([0.88, 0.62, 0.05], [0.10, 0.02, 0.20], [0.85, 0.85, 0.82]),
        "Mei" => c([0.30, 0.06, 0.62], [0.04, 0.05, 0.06], [0.02, 0.62, 0.70]),
        "Naomi" => c([0.70, 0.68, 0.63], [0.42, 0.02, 0.10], [0.03, 0.03, 0.04]),
        "Luca" => c([0.03, 0.24, 0.12], [0.36, 0.28, 0.18], [0.75, 0.05, 0.05]),
        _ => c([0.70, 0.70, 0.68], [0.03, 0.09, 0.62], [0.85, 0.03, 0.25]),
    }
}

fn someone(name: &str) -> Skater {
    Skater::new(name, colours(name), 6000).unwrap_or_else(|| panic!("{name} is not in the cast"))
}

/// Somebody holds the camera.
fn shake(t: f32, k: f32) -> Vec3 {
    let n = |a: f32, hz: f32| noise(Vec3::new(t * hz, a * 9.1 + k, 0.5)) - 0.5 + 0.3 * (noise(Vec3::new(t * hz * 3.1, a * 5.7 + k, 7.5)) - 0.5);
    Vec3::new(n(1.0, 0.8), n(2.0, 1.0), n(3.0, 0.8)) * 0.045
}

fn smooth(p: &[Vec3], fps: f32, t: f32, over: f32) -> Vec3 {
    let n = 12;
    (0..=2 * n)
        .map(|k| {
            let x = ((t + (k as f32 / n as f32 - 1.0) * over) * fps).clamp(0.0, p.len() as f32 - 1.001);
            p[x as usize].lerp(p[x as usize + 1], x.fract())
        })
        .sum::<Vec3>()
        / (2 * n + 1) as f32
}

fn library(style: &Style) -> Arc<Database> {
    Arc::new(own::database(style))
}

fn straight(speed: f32, from: f32) -> impl Fn(f32, &foreplay_motion::control::Simulation) -> Wish {
    move |t, _| Wish { velocity: Vec3::Z * if t < from { 0.0 } else { speed }, facing: Some(0.0) }
}

impl Take {
    pub fn at(&mut self, t: f32) -> Vec<Shown> {
        self.acts.iter_mut().flat_map(|a| a.at(t)).collect()
    }

    /// The act's time at a time of the film.
    pub fn warp(&self, film: f32) -> f32 {
        let (mut sum, mut was) = (0.0, (0.0, self.speed[0].1));
        for &(at, rate) in self.speed.iter().chain(&[(f32::INFINITY, self.speed[self.speed.len() - 1].1)]) {
            let to = at.min(film);
            if to > was.0 {
                let end = if at.is_finite() && at > was.0 { was.1 + (rate - was.1) * (to - was.0) / (at - was.0) } else { rate };
                sum += (to - was.0) * 0.5 * (was.1 + end);
            }
            if film <= at {
                break;
            }
            was = (at, rate);
        }
        sum
    }

    pub fn new(name: &str) -> Option<Self> {
        let normal = vec![(0.0, 1.0)];
        let mut take = Self { people: vec![], things: vec![], acts: vec![], seconds: 5.0, speed: normal, eye: Box::new(|_| Eye::new(Vec3::Z, Vec3::ZERO, 0.0, Lens::Long(40.0))), marks: vec![], report: String::new(), bands: vec![] };
        match name {
            // In front of and behind tall letters (a file of props), both ways.
            "title" => {
                let who: [(&str, Style, f32, f32, f32); 6] = [
                    ("Alma", Style::confident(), 1.42, -6.3, 1.65),
                    ("Kofi", Style::relaxed(), -1.34, 5.6, 0.95),
                    ("Mei", Style::confident(), -1.45, 8.3, 2.35),
                    ("Ellis", Style::default(), 1.36, -8.6, 0.25),
                    ("Wren", Style::default(), 1.40, -4.0, -4.2),
                    ("Dorian", Style::confident(), -1.40, 4.6, -4.4),
                ];
                for (name, style, v, x, z) in who {
                    let p = someone(name);
                    let wish = move |_: f32, _: &foreplay_motion::control::Simulation| Wish { velocity: Vec3::X * v, facing: Some(FRAC_PI_2 * v.signum()) };
                    let g = Going::new(&p.person, &library(&style), Way::Instinct, Vec3::new(x, 0.0, z), FRAC_PI_2 * v.signum(), 9.0, wish);
                    take.acts.push(Box::new(Later(g, 0.6)));
                    take.people.push(p);
                }
                take.seconds = 7.0;
                take.eye = Box::new(|t| {
                    let k = step(0.0, 7.0, t);
                    let at = Vec3::new(-2.6 + 3.4 * k, 0.55 + 0.75 * k, 7.6 + 0.5 * k);
                    Eye::new(at + shake(t, 21.0) * 0.6, Vec3::new(-0.15 + 0.15 * k, 1.72, -2.0) + shake(t, 22.0) * 0.4, 0.0, Lens::Long(46.0))
                });
            }
            // Six people walk out from in front of the name, past the camera.
            "end" => {
                let who: [(&str, Style, f32, f32, f32); 6] = [
                    ("Dorian", Style::confident(), 1.46, -1.15, -0.2),
                    ("Wren", Style::default(), 1.42, 1.05, -0.4),
                    ("Kofi", Style::relaxed(), 1.36, 2.25, 0.1),
                    ("Mei", Style::confident(), 1.44, -2.35, 0.2),
                    ("Naomi", Style::confident(), 1.44, 3.45, -0.5),
                    ("Luca", Style::default(), 1.38, -3.55, -0.5),
                ];
                for (name, style, v, x, z) in who {
                    let p = someone(name);
                    let g = Going::new(&p.person, &library(&style), Way::Instinct, Vec3::new(x, 0.0, z - 1.4), 0.0, 10.0, straight(v, 0.0));
                    take.acts.push(Box::new(Later(g, 1.0)));
                    take.people.push(p);
                }
                take.seconds = 9.0;
                take.eye = Box::new(|t| {
                    let k = step(0.0, 9.0, t);
                    let at = Vec3::new(0.5 - 0.5 * k, 0.55 + 0.25 * k, 6.0 + 0.7 * k);
                    Eye::new(at + shake(t, 23.0) * 0.6, Vec3::new(0.0, 1.25, -2.0) + shake(t, 24.0) * 0.4, 0.0, Lens::Long(46.0))
                });
            }
            // The same wishes side by side: looped clips on a dragged body on the left, Instinct on the right.
            "versus" => {
                for (way, x) in [(Way::Loops, -3.9), (Way::Instinct, 0.85)] {
                    let p = someone("Dorian");
                    let wish = |t: f32, _: &foreplay_motion::control::Simulation| {
                        let to = |x: f32, z: f32| Vec3::new(x, 0.0, z).normalize();
                        let velocity = match t {
                            t if t < 0.5 => Vec3::ZERO,
                            t if t < 2.7 => to(1.0, 0.25) * 1.45,
                            t if t < 4.5 => to(-0.55, 1.0) * 1.45,
                            t if t < 6.4 => to(-1.0, -0.6) * 1.6,
                            _ => Vec3::ZERO,
                        };
                        Wish { velocity, facing: None }
                    };
                    let g = Going::new(&p.person, &library(&Style::default()), way, Vec3::new(x, 0.0, -1.2), FRAC_PI_2, 9.0, wish);
                    take.report += &format!("feet that stand slide {:.1} cm/s; ", g.slide);
                    take.marks.extend(g.marks.iter().cloned());
                    take.acts.push(Box::new(g));
                    take.people.push(p);
                }
                take.seconds = 7.6;
                take.eye = Box::new(|t| {
                    let at = Vec3::new(0.35 - 0.09 * t, 1.95, 6.9);
                    Eye::new(at + shake(t, 31.0) * 0.5, Vec3::new(0.0, 1.22, -1.0) + shake(t, 32.0) * 0.3, 0.0, Lens::Long(42.0))
                });
            }
            // Towards the camera; a foot lands and the stone lights up.
            "walk" => {
                let p = someone("Alma");
                let g = Going::new(&p.person, &library(&Style::confident()), Way::Instinct, Vec3::new(0.2, 0.0, -20.0), 0.0, 12.0, straight(1.38, 0.0));
                let path = g.path.clone();
                take.seconds = 8.0;
                take.report = format!("feet that stand slide {:.1} cm/s", g.slide);
                take.marks.clone_from(&g.marks);
                take.speed = vec![(0.0, 1.0)];
                take.eye = Box::new(move |t| {
                    let me = smooth(&path, 30.0, t + 1.0, 0.8);
                    let up = step(1.2, 5.6, t);
                    let at = me + Vec3::new(-0.75 + 0.55 * up, 0.26 + 0.98 * up, 2.75 + 0.55 * up);
                    let to = me + Vec3::new(0.0, 0.22 + 0.93 * up, 0.35 - 0.35 * up);
                    Eye::new(at + shake(t, 1.0), to + shake(t, 2.0) * 0.6, 0.0, Lens::Long(35.0))
                });
                // The act is a second in when the film starts.
                take.acts.push(Box::new(Later(g, 1.0)));
                for m in &mut take.marks {
                    match m {
                        Mark::Print { born, .. } | Mark::Slide { born, .. } => *born -= 1.0,
                    }
                }
                take.people.push(p);
            }
            // The same wishes twice: looped clips on a body that is dragged about, and Instinct.
            "loops" | "instinct" => {
                let p = someone("Dorian");
                let way = if name == "loops" { Way::Loops } else { Way::Instinct };
                let wish = |t: f32, _: &foreplay_motion::control::Simulation| {
                    let to = |x: f32, z: f32| Vec3::new(x, 0.0, z).normalize();
                    let velocity = match t {
                        t if t < 0.5 => Vec3::ZERO,
                        t if t < 2.7 => to(1.0, 0.25) * 1.45,
                        t if t < 4.5 => to(-0.55, 1.0) * 1.45,
                        t if t < 6.4 => to(-1.0, -0.6) * 1.6,
                        _ => Vec3::ZERO,
                    };
                    Wish { velocity, facing: None }
                };
                let g = Going::new(&p.person, &library(&Style::default()), way, Vec3::new(-1.7, 0.0, -1.9), FRAC_PI_2, 9.0, wish);
                take.seconds = 7.6;
                take.report = format!("feet that stand slide {:.1} cm/s", g.slide);
                take.marks.clone_from(&g.marks);
                take.eye = Box::new(move |t| {
                    let at = Vec3::new(1.1 - 0.09 * t, 1.95, 4.9);
                    Eye::new(at + shake(t, 3.0) * 0.5, Vec3::new(-0.25, 0.66, -0.75), 0.0, Lens::Long(37.0))
                });
                take.acts.push(Box::new(g));
                take.people.push(p);
            }
            "run" => {
                let (a, b) = (someone("Wren"), someone("Kofi"));
                let go = |p: &Skater, style: &Style, from: Vec3, v: f32| Going::new(&p.person, &library(style), Way::Instinct, from, 0.0, 9.0, straight(v, 0.0));
                let ga = go(&a, &Style::default(), Vec3::new(-0.75, 0.0, -44.0), 5.4);
                let gb = go(&b, &Style::relaxed(), Vec3::new(0.65, 0.0, -45.1), 5.4);
                take.seconds = 6.0;
                take.report = format!("feet that stand slide {:.1} and {:.1} cm/s", ga.slide, gb.slide);
                let path = ga.path.clone();
                take.eye = Box::new(move |t| {
                    let me = smooth(&path, 30.0, t + 1.6, 0.6) + Vec3::new(0.7, 0.0, -0.4);
                    let k = step(0.0, 6.0, t);
                    let at = me + Vec3::new(2.7 - 0.9 * k, 0.55 + 0.45 * k, 1.6 + 2.6 * k);
                    Eye::new(at + shake(t, 5.0) * 1.5, me + Vec3::new(-0.1, 0.92, 0.15) + shake(t, 6.0), 0.0, Lens::Long(42.0))
                });
                take.acts.push(Box::new(Later(ga, 1.6)));
                take.acts.push(Box::new(Later(gb, 1.6)));
                take.people.extend([a, b]);
            }
            "great" | "blade" | "fists" => {
                let cut = |angle: f32, wait: f32| (Blow::Cut { angle }, 1.25, wait);
                let (who, arms, chain): (_, _, Vec<(Blow, f32, f32)>) = match name {
                    "great" => ("Alma", Arms::Great, vec![cut(-35.0, 0.7), cut(180.0, 0.0), (Blow::Spin { left: false }, 1.2, 0.0), (Blow::Leap, 1.3, 0.35), cut(20.0, 0.1)]),
                    "blade" => ("Mei", Arms::Blade, vec![cut(-140.0, 0.6), cut(20.0, 0.0), (Blow::Spin { left: false }, 1.25, 9.0), cut(-140.0, 9.0), cut(20.0, 0.0)]),
                    _ => ("Dorian", Arms::Fists, vec![(Blow::Straight { lead: true }, 1.52, 0.6), (Blow::Straight { lead: false }, 1.52, 0.02), (Blow::Hook { lead: true }, 1.5, 0.02), (Blow::Uppercut { lead: false }, 1.45, 0.05), (Blow::Slip { left: true }, 1.4, 0.25), (Blow::RoundKick, 1.35, 0.1), (Blow::SideKick, 1.1, 0.35)]),
                };
                let p = someone(who);
                let mut f = Fight::new(&p.person, arms, Vec3::new(0.0, 0.0, -1.2), 0.35, &chain);
                let end = f.end();
                let starts: Vec<String> = f.blows.iter().map(|b| format!("{:.2}+{:.2}", b.0, b.1.hit)).collect();
                take.report = format!("blows at {}, over at {end:.2}; {}", starts.join(" "), f.jumps());
                // Slower through the turn that matters.
                let hard = f.blows[match name { "great" | "blade" => 3, _ => 6 }].clone();
                take.speed = vec![(0.0, 1.0), (hard.0, 1.0), (hard.0 + 0.10, 0.30), (hard.0 + 0.10 + (hard.1.hit + 0.12 - 0.065) / 0.30, 0.30), (hard.0 + 0.30 + (hard.1.hit + 0.12 - 0.065) / 0.30, 1.0)];
                take.seconds = (0..400).map(|i| i as f32 * 0.05).find(|t| take.warp(*t) > end + 0.25).unwrap_or(10.0);
                let path: Vec<Vec3> = (0..((end + 3.0) * 30.0) as usize).map(|i| f.place(i as f32 / 30.0)).collect();
                let keys = take.speed.clone();
                let long = take.seconds;
                let (near, turn) = match name { "great" => (3.7, (0.30, 1.75)), "blade" => (3.7, (2.5, 1.2)), _ => (3.5, (1.95, 0.85)) };
                take.eye = Box::new(move |t| {
                    let clock = Self { people: vec![], things: vec![], acts: vec![], seconds: 0.0, speed: keys.clone(), eye: Box::new(|_| Eye::new(Vec3::Z, Vec3::ZERO, 0.0, Lens::Long(40.0))), marks: vec![], report: String::new(), bands: vec![] };
                    let me = smooth(&path, 30.0, clock.warp(t), 0.9);
                    let k = step(0.0, long, t);
                    let a = turn.0 + (turn.1 - turn.0) * k;
                    let at = me + Quat::from_rotation_y(a) * Vec3::Z * near + Vec3::Y * (0.75 + 0.35 * k);
                    Eye::new(at + shake(t, 8.0), me + Vec3::Y * 1.02 + shake(t, 9.0) * 0.7, 0.0, Lens::Long(38.0))
                });
                if arms != Arms::Fists {
                    take.things.extend(sword(arms == Arms::Great).into_iter().map(|d| (0, d)));
                }
                let _ = f.at(0.0);
                take.acts.push(Box::new(f));
                take.people.push(p);
            }
            "hug" | "shake" | "argue" | "wave" => {
                let (pair, kind, start, seed) = match name {
                    "hug" => (["Kofi", "Naomi"], Kind::Hug, 0.35, 7),
                    "shake" => (["Dorian", "Wren"], Kind::Handshake, 0.5, 3),
                    "argue" => (["Mei", "Luca"], Kind::Argue, 0.2, 5),
                    _ => (["Ellis", "Alma"], Kind::Wave, 0.3, 2),
                };
                let two = pair.map(someone);
                let m = Meeting::new([&two[0].person, &two[1].person], kind, seed, Vec3::new(0.0, 0.0, -0.6), FRAC_PI_2, start);
                take.seconds = (m.duo.seconds() + start + 0.35).min(if kind == Kind::Argue { 7.0 } else { 9.0 });
                take.report = format!("together at {:.2}, over at {:.2}", start + m.duo.touch(), start + m.duo.seconds());
                let long = take.seconds;
                let (a0, a1, near, fov) = match name {
                    "hug" => (-0.55, 0.75, 2.9, 38.0),
                    "shake" => (0.55, 0.10, 3.0, 36.0),
                    "argue" => (-0.25, 0.35, 2.7, 38.0),
                    _ => (2.4, 2.8, 4.4, 36.0),
                };
                take.eye = Box::new(move |t| {
                    let k = step(0.0, long, t);
                    let a: f32 = a0 + (a1 - a0) * k;
                    let c = Vec3::new(0.0, 1.13, -0.6);
                    let at = c + Vec3::new(a.sin(), 0.10, a.cos()) * near * (1.0 - 0.10 * k);
                    Eye::new(at + shake(t, 11.0) * 0.8, c + shake(t, 12.0) * 0.5, 0.0, Lens::Long(fov))
                });
                take.acts.push(Box::new(m));
                take.people.extend(two);
            }
            "crowd" => {
                let old = Style { bounce: 0.014, stride_s: 1.25, arm_swing: 9.0, elbow: 34.0, lean: 11.0, head_down: 10.0, ..Style::tired() };
                let who: [(&str, Style, f32, f32, f32); 7] = [
                    ("Dorian", Style::confident(), 1.42, -0.9, -23.4),
                    ("Wren", Style::default(), 1.40, 0.55, -23.0),
                    ("Kofi", Style::relaxed(), 1.30, 1.85, -23.6),
                    ("Mei", Style::confident(), 1.38, -2.15, -23.9),
                    ("Ellis", old, 1.22, -0.2, -25.0),
                    ("Naomi", Style::confident(), 1.44, 1.15, -25.6),
                    ("Luca", Style::tired(), 1.30, -1.6, -25.8),
                ];
                let mut slides = vec![];
                for (name, style, v, x, z) in who {
                    let p = someone(name);
                    let g = Going::new(&p.person, &library(&style), Way::Instinct, Vec3::new(x, 0.0, z), 0.0, 13.0, straight(v, 0.0));
                    slides.push(g.slide);
                    take.acts.push(Box::new(Later(g, 1.0)));
                    take.people.push(p);
                }
                take.seconds = 8.0;
                take.report = format!("feet that stand slide {slides:.1?} cm/s");
                take.eye = Box::new(|t| {
                    let z = -23.4 + 1.37 * (t + 1.0);
                    let k = step(0.0, 8.0, t);
                    let at = Vec3::new(-1.7 + 3.0 * k, 0.62 + 0.65 * k, z + 4.7 - 0.5 * k);
                    Eye::new(at + shake(t, 14.0), Vec3::new(-0.05, 1.02, z - 0.5) + shake(t, 15.0) * 0.5, 0.0, Lens::Long(40.0))
                });
            }
            _ => return None,
        }
        take.bands = vec![false; take.people.len()];
        Some(take)
    }
}

/// Somebody who is already on their way.
struct Later(Going, f32);

impl Act for Later {
    fn at(&mut self, t: f32) -> Vec<Shown> {
        self.0.at(t + self.1)
    }
}
