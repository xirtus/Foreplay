//! Working muscles and soft flesh (`foreplay_people::Flesh`) on the people of
//! the island: thighs that take the landing, a belly that comes after.
//!
//! It runs on a thread of its own, about 5 ms a frame: a frame takes what the
//! last one's pose did and turns it with the body.

use super::people::Laid;
use bevy_math::{Affine3A, Mat4, Vec3};
use foreplay_gameplay::{AnimState, AvatarMode};
use foreplay_people::{Flesh, FleshDrive, Flex, Load, MUSCLE_GROUPS, Person, Region};
use foreplay_skin::Vitals;
use std::sync::{Mutex, mpsc};

/// Kilograms of a thing in the hand. GUESS: between a pistol and a rifle.
const IN_HAND: f32 = 2.5;
/// Blows are evened out over this many seconds. The learned movement comes in
/// steps of 1/30 s joined by straight lines: a knee in a steady run triples its
/// speed from one frame to the next, and flesh would snap 17 mm out and back.
const EVEN: f32 = 0.04;

struct Job {
    laid: Laid,
    place: Affine3A,
    drive: FleshDrive,
    dt: f32,
}

/// The flesh of one person.
pub struct GameFlesh {
    /// What the body does now ([`Self::does`]).
    pub drive: FleshDrive,
    /// Something is in the left and right hand.
    pub carries: [bool; 2],
    /// How much of it shows: 0 none, 1 true to life.
    pub amount: f32,
    /// Waits for every frame's own flesh (films, stills and tests).
    pub in_step: bool,
    mass_kg: f32,
    jobs: mpsc::Sender<Job>,
    /// Locked only so that a person can be drawn from several threads.
    done: Mutex<mpsc::Receiver<Vec<Vec3>>>,
    /// What to add to the skin, in the frame of the body.
    now: Vec<Vec3>,
    busy: bool,
    /// When the thread got the pose it works on, and how much of the flesh
    /// shows by now: it comes in over a second.
    sent: f32,
    shown: f32,
    /// Game time the thread has not been given yet.
    owed: f32,
    last_t: Option<f32>,
    /// Where in a breath they are, 0..1.
    breath: f32,
}

impl GameFlesh {
    /// Muscles and fat for `person`. Returns at once; they join some seconds
    /// later, and until then the body follows its bones.
    pub fn new(person: &Person) -> Self {
        let (jobs, todo) = mpsc::channel::<Job>();
        let (tx, done) = mpsc::channel();
        let who = person.clone();
        std::thread::Builder::new()
            .name("flesh".into())
            .spawn(move || {
                let Ok(mut flesh) = Flesh::new(&who) else { return };
                // Everybody here is dressed, and a top holds what is under it.
                let top: Vec<f32> = who.regions().iter().map(|r| f32::from(u8::from(*r == Region::Top))).collect();
                flesh.jiggle.wear(&top, 1.0);
                flesh.jiggle.controls.even = EVEN;
                while let Ok(j) = todo.recv() {
                    let moved = flesh.step(&j.laid.mats, &j.laid.skin, &j.place, &j.drive, j.dt).to_vec();
                    if tx.send(moved).is_err() {
                        return;
                    }
                }
            })
            .ok();
        Self {
            drive: FleshDrive::default(),
            carries: [false; 2],
            amount: 1.0,
            in_step: false,
            mass_kg: person.mass_kg,
            jobs,
            done: Mutex::new(done),
            now: Vec::new(),
            busy: false,
            sent: 0.0,
            shown: 0.0,
            owed: 0.0,
            last_t: None,
            breath: 0.0,
        }
    }

    /// Tells the muscles what the avatar does.
    pub fn does(&mut self, a: &AnimState) {
        (self.drive.load, self.drive.flex) = works(a, self.mass_kg);
    }

    /// Hands the body to the thread if it is free, and lays the newest flesh on it.
    pub fn lay(&mut self, laid: &mut Laid, model: Mat4, vitals: Option<&Vitals>, t: f32) {
        let dt = self.last_t.map_or(0.0, |l| (t - l).clamp(0.0, 1.0));
        self.last_t = Some(t);
        self.owed += dt;
        self.take(false, t);
        if !self.busy {
            let mut drive = self.drive;
            if let Some(v) = vitals {
                // The body lives faster than the clock, its breath does not.
                self.breath = (self.breath + dt * v.breaths_per_min() / 60.0).fract();
                drive.motion = v.motion_at(self.breath);
            }
            if let Some(l) = &mut drive.load {
                for (kg, has) in l.hands.iter_mut().zip(self.carries) {
                    if has && *kg == 0.0 {
                        *kg = IN_HAND;
                    }
                }
            }
            let job = Job { laid: laid.clone(), place: Affine3A::from_mat4(model), drive, dt: std::mem::take(&mut self.owed) };
            self.busy = self.jobs.send(job).is_ok();
            self.sent = t;
        }
        if self.in_step {
            self.take(true, t);
        }
        if !self.now.is_empty() {
            self.shown = if self.in_step { 1.0 } else { (self.shown + dt).min(1.0) };
        }
        let amount = self.amount * self.shown * self.shown * (3.0 - 2.0 * self.shown);
        for (p, d) in laid.skin.iter_mut().zip(&self.now) {
            *p = (Vec3::from(*p) + *d * amount).into();
        }
    }

    fn take(&mut self, wait: bool, t: f32) {
        if !self.busy {
            return;
        }
        let Ok(done) = self.done.get_mut() else { return };
        let got = if wait { done.recv().ok() } else { done.try_recv().ok() };
        if let Some(moved) = got {
            self.busy = false;
            // The first one waited for the muscles: its pose is long gone.
            if (t - self.sent).abs() < 0.25 {
                self.now = moved;
            }
        }
    }
}

/// What carries the body in each way of moving, and what it does on purpose.
/// The efforts are GUESSES; those on the ground come from the movement itself.
fn works(a: &AnimState, mass_kg: f32) -> (Option<Load>, Flex) {
    let mut flex = Flex::default();
    let mut tense = |names: &[&str], effort: f32| {
        for (g, f) in MUSCLE_GROUPS.iter().zip(&mut flex) {
            if names.contains(g) {
                *f = [effort.clamp(0.0, 1.0); 2];
            }
        }
    };
    let load = match a.mode {
        AvatarMode::Swim | AvatarMode::Dive | AvatarMode::Paddle => {
            let hard = 0.1 + 0.2 * a.speed;
            tense(&["lats", "pecs", "delts", "triceps", "forearm_muscles"], hard);
            if a.mode != AvatarMode::Paddle {
                tense(&["glutes", "quads", "hip_flexors", "calf_muscles"], 0.7 * hard);
            }
            None
        }
        AvatarMode::Wingsuit | AvatarMode::Parachute | AvatarMode::Jetpack => {
            tense(&["delts", "rear_shoulder", "lower_back", "glutes"], 0.3);
            None
        }
        AvatarMode::Driving | AvatarMode::Wipeout => {
            tense(&["forearm_muscles", "abs", "lower_back"], 0.1);
            None
        }
        // The wall carries most of the body by the hands.
        AvatarMode::Climb => Some(Load { hands: [-0.3 * mass_kg; 2], ..Load::default() }),
        _ => {
            // Legs get ready before they touch down.
            if !a.grounded && a.velocity.y < -1.0 {
                tense(&["quads", "calf_muscles", "hamstrings", "glutes"], 0.25);
            }
            Some(Load::default())
        }
    };
    (load, flex)
}

#[cfg(test)]
mod tests;
