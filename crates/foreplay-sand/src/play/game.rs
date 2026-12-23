//! Hold the tide: build while the beach is dry, then see how long the keep stands as the sea comes up.
use super::{Play, stage::*};
use bevy_math::Vec3;
use std::f32::consts::TAU;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Off,
    Build,
    Tide,
    Down,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Game {
    pub phase: Phase,
    pub t: f32,
    /// seconds to build in
    pub build: f32,
    /// how far the sea is up, in metres
    pub level: f32,
    /// seconds the flag has stood
    pub held: f32,
    pub best: f32,
    pub won: bool,
    pub over: bool,
}
impl Game {
    pub fn on(&self) -> bool {
        self.phase != Phase::Off
    }
}
/// the sea at its highest, and the seconds that win
const FULL: f32 = 0.42;
const WIN: f32 = 180.0;
impl Play {
    pub(super) fn game_start(&mut self) {
        self.game = Game {
            phase: Phase::Build,
            build: 150.0,
            best: self.game.best,
            ..Default::default()
        };
        self.flag.hide(&mut self.st);
        self.erode = 0.7;
        self.set_surf(0.75);
    }
    pub fn game_stop(&mut self) {
        self.game.phase = Phase::Off;
        self.game.level = 0.0;
        self.erode = 1.0;
        self.set_surf(1.0);
        self.set_tide(0.0);
        self.flag.hide(&mut self.st);
    }
    /// The highest built sand near you.
    fn highest(&self) -> Option<Vec3> {
        let b = self.body.pos;
        let mut best: Option<Vec3> = None;
        for r in 0..14 {
            for i in 0..16 {
                let (s, c) = (i as f32 / 16.0 * TAU).sin_cos();
                let p = flat(b) + v(s, 0.0, c) * r as f32 * 0.3;
                let y = self.st.top(p, 0.16);
                if y > -5.0 && best.is_none_or(|b| y > b.y) {
                    best = Some(v(p.x, y, p.z));
                }
            }
        }
        let best = best?;
        let mut top = best;
        for i in -8..=8 {
            for j in -8..=8 {
                let p = best + v(i as f32, 0.0, j as f32) * 0.025;
                let y = self.st.top(p, 0.014);
                if y > top.y - 0.001 {
                    top = v(p.x, y, p.z);
                }
            }
        }
        Some(top)
    }
    /// Plant the flag and let the tide turn.
    pub fn ready(&mut self) {
        if self.game.phase != Phase::Build {
            return;
        }
        let Some(h) = self.highest() else {
            return self
                .say("Build something first: fill the bucket with damp sand and turn it out.");
        };
        let foot = (0..12)
            .map(|i| {
                let (s, c) = (i as f32 / 12.0 * TAU).sin_cos();
                self.st.surf(h + v(s, 0.0, c) * 0.5)
            })
            .fold(9.0, f32::min);
        if foot > 0.73 {
            return self.say(
                "The sea never comes this far up. Build closer to the water, below the dry sand.",
            );
        }
        (self.game.phase, self.game.t, self.game.held) = (Phase::Tide, 0.0, 0.0);
        self.flag.plant(&mut self.st, h + Vec3::Y * 0.035);
        self.chime(&[(880.0, 0.16, 0.0), (1320.0, 0.12, 0.12)]);
    }
    fn chime(&mut self, a: &[(f32, f32, f32)]) {
        for (f, v, at) in a {
            self.st.hear(Sound::Chime(*f, *v, *at));
        }
    }
    pub(super) fn game_update(&mut self, dt: f32) {
        let g = &mut self.game;
        g.t += dt;
        match g.phase {
            Phase::Off => {}
            Phase::Build => {
                if g.t >= g.build {
                    self.ready();
                    let g = &mut self.game;
                    if g.phase == Phase::Build {
                        g.t = g.build - 20.0;
                    }
                }
            }
            Phase::Tide => {
                g.held = g.t;
                g.level = (g.t * 0.0055).clamp(0.0, FULL);
                let won = g.t > WIN && self.flag.up;
                if won || !self.flag.up {
                    (g.phase, g.won, g.best, g.t) = (Phase::Down, won, g.best.max(g.held), 0.0);
                }
                let level = g.level;
                self.set_tide(level);
                if won {
                    self.chime(&[
                        (880.0, 0.16, 0.0),
                        (1175.0, 0.14, 0.12),
                        (1568.0, 0.14, 0.24),
                    ]);
                } else if !self.flag.up {
                    self.st.hear(Sound::Slump(1.2));
                    self.chime(&[(392.0, 0.14, 0.0), (294.0, 0.14, 0.18)]);
                }
            }
            Phase::Down => g.over |= g.t > 3.5,
        }
    }
}
