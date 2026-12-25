// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Where the picture is taken from.
use crate::game::Game;
use bevy_math::Vec3;
use foreplay_swell::look::Eye;
use foreplay_swell::ride::{OUT, State};
use foreplay_swell::surfer::Surfer;
use foreplay_swell::wave::ease;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum View {
    /// Behind the surfer, and into the tube's mouth when they are in it.
    #[default]
    Follow,
    /// Their own eyes.
    Eyes,
    /// From the air.
    Drone,
    /// From a boat in the channel.
    Boat,
}

impl View {
    pub fn next(self) -> Self {
        match self {
            Self::Follow => Self::Eyes,
            Self::Eyes => Self::Drone,
            Self::Drone => Self::Boat,
            Self::Boat => Self::Follow,
        }
    }

    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
            "follow" => Self::Follow,
            "eyes" => Self::Eyes,
            "drone" => Self::Drone,
            "boat" => Self::Boat,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct Camera {
    pub view: View,
    // place and target, measured from the surfer; how far the view has moved into the tube
    seat: Option<(Vec3, Vec3)>,
    in_tube: f32,
    wet: f32,
    /// Riding, under water with the surfer, or beside them at the surface.
    place: Place,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Place {
    #[default]
    Ride,
    Under,
    Top,
    /// Paddling for the wave with this number.
    Out(u32),
}

impl Camera {
    pub fn new(view: View) -> Self {
        Self { view, ..Default::default() }
    }

    pub fn look(&mut self, g: &Game, surfer: &mut Surfer, dt: f32) -> Eye {
        let r = &g.ride;
        let (here, time) = (r.at + g.pace.vel * g.ahead, g.time + g.ahead);
        let goal = if r.tube > 0.35 { 1.0 } else { 0.0 };
        self.in_tube += (goal - self.in_tube) * (1.0 - (-dt * 1.7).exp());
        let k = ease(0.0, 1.0, self.in_tube);
        let air = if r.state == State::Air { ease(0.1, 0.6, r.held) } else { 0.0 };
        // a fall takes the view down too: a cut, behind water running off the glass
        let place = match r.state {
            State::Swim if self.place == Place::Under && r.held < 0.7 => Place::Under,
            State::Down if self.view == View::Follow && (r.under > 0.5 || self.place == Place::Under) => Place::Under,
            State::Swim => Place::Top,
            State::Down => self.place,
            State::Paddle if r.held >= OUT => Place::Out(r.waves),
            State::Paddle => Place::Top,
            _ => Place::Ride,
        };
        // up on the feet the same view goes along
        if place != self.place && !(place == Place::Ride && matches!(self.place, Place::Out(_))) {
            self.place = place;
            self.seat = None;
            self.wet = 1.0;
        }
        self.place = place;
        let ((at, to), fov, soft) = match self.view {
            // off the board: from below against the light, then over the swimmer to the wave that goes on
            View::Follow if place == Place::Under => ((Vec3::new(-2.0, -0.9, -3.0), Vec3::new(0.3, 0.35, 0.0)), 66.0, 1.2),
            View::Follow if place == Place::Top => ((Vec3::new(-1.8, 1.35, -3.6), Vec3::new(0.9, 0.1, 0.4)), 56.0, 1.6),
            // from the beach, the wave coming up behind them
            View::Follow if matches!(place, Place::Out(_)) => ((Vec3::new(3.6, 0.9, 4.6), Vec3::new(-0.3, 0.75, -1.6)), 58.0, 1.4),
            View::Follow => {
                let open = (Vec3::new(-5.6, 1.5 - 0.4 * air, 3.9), Vec3::new(4.5, 1.0 + 0.4 * air, -0.9));
                let tube = (Vec3::new(4.4, 0.85, 2.5), Vec3::new(0.0, 0.85, 0.05));
                // round the open side, not through the surfer
                let round = Vec3::Z * 2.4 * (k * std::f32::consts::PI).sin();
                ((open.0.lerp(tube.0, k) + round, open.1.lerp(tube.1, k)), 62.0 - 14.0 * k, 5.0)
            }
            View::Eyes => {
                let (head, _) = surfer.eyes();
                let (at, way) = (head + g.gone() - here + r.nose * 0.26 + r.up * 0.05, (r.nose + Vec3::X * 1.3).normalize());
                ((at, at + way * 4.0 - Vec3::Y * 0.8), 84.0, 26.0)
            }
            View::Drone => ((Vec3::new(5.0, 6.2, 11.5), Vec3::new(0.5, 0.8, -1.5)), 50.0, 2.0),
            View::Boat => ((Vec3::new(17.0, 1.1, 7.5), Vec3::new(0.0, 1.1, 0.0)), 28.0, 3.0),
        };
        let s = self.seat.get_or_insert((at, to));
        let pull = 1.0 - (-dt * soft).exp();
        s.0 = s.0.lerp(at, pull);
        s.1 = s.1.lerp(to, pull);
        let (mut at, to) = (s.0 + here, s.1 + here);
        // never under water
        let rung = g.wave.nearest(at, time, None);
        let skin = g.wave.spot(at.x, rung, time);
        let over = (at - skin.at).dot(skin.normal);
        let keep = if self.view == View::Eyes { 0.12 } else { 0.35 };
        if place == Place::Under {
            at -= skin.normal * (over + 0.6).max(0.0);
        } else if over < keep {
            at += skin.normal * (keep - over);
        }
        let splash = if r.state == State::Down && place != Place::Under || self.view == View::Eyes && r.tube > 0.2 { 1.0 } else { 0.35 * k };
        self.wet += (splash - self.wet) * (1.0 - (-dt * if splash > self.wet { 5.0 } else { 0.5 }).exp());
        let roll = if self.view == View::Eyes { r.up * 0.35 } else { Vec3::ZERO };
        Eye { at, to, up: (Vec3::Y + roll).normalize(), fov, wet: if self.wet < 0.02 { 0.0 } else { self.wet }, under: place == Place::Under }
    }
}
